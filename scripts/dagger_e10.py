"""DAgger para a imitação do E10: o agente de regras é uma função do estado, então rotula qualquer estado.

    python -m scripts.dagger_e10 --out runs/e10/dagger_seed97 --seed 97

A iteração 0 é clonagem de comportamento simples sobre jogadas do agente de regras
(como em scripts.imitate_e10). A iteração k >= 1 joga com a política ATUAL (ações
amostradas; com probabilidade beta, por jogador e por passo, executa-se a ação do
agente de regras), registra cada estado visitado rotulado com a ação do agente de
regras, soma ao conjunto e retreina (partida a quente). O beta cai 0,5, 0,3, 0,1, 0,0,
para os dados irem dos estados do especialista para os do próprio aprendiz. Só
demonstrações; sem shaping de recompensa.

O checkpoint de cada iteração é salvo em ``<out>/iter<k>/checkpoint_gs0.pt``.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scripts.imitate_e10 import GAMMA, SCENARIOS, collect, train_bc

DAGGER_SEED = 9_400_000
BETAS = (0.5, 0.3, 0.1, 0.0)


def rollout_task(task):
    kind, name, seed, checkpoint, beta = task
    from arena.agents import BaseAgent, BuiltinAI
    from arena.match import _make_engine, play_match
    from core.db5_encoder import encode_raw
    from scripts.eval_e10_agents import make_agent
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures()
    expert = make_agent('scripted', seed)
    learner = make_agent(f'ckpt:{checkpoint}:sample', seed)
    rng = np.random.default_rng(seed)
    trace = []

    class Mixed(BaseAgent):
        controlled_players = 4

        def __init__(self):
            self.name = 'dagger'

        def act(self, observations):
            features = encode_raw(observations)
            labels = [int(a) for a in expert.decide(observations, features)]
            own = [int(a) for a in learner.decide(observations, features)]
            trace.append((features.copy(), labels))
            return [l if rng.random() < beta else o for l, o in zip(labels, own)]

    agent = Mixed()
    try:
        if kind == 'exercise':
            env = _make_engine(4, 0, seed, name, False, None)
            try:
                obs = env.reset(); done = False
                while not done:
                    obs, _, done, _ = env.step(agent.act(obs))
                score = [int(v) for v in obs[0]['score']]
            finally:
                env.close()
            ret = 5.0 * (score[0] - score[1])
        else:
            opponent = BuiltinAI()
            try:
                play_match(agent, opponent, seed=seed)
            finally:
                opponent.close()
            ret, score = float('nan'), None
    finally:
        expert.close(); learner.close()
    steps = len(trace)
    returns = ret * GAMMA ** np.arange(steps - 1, -1, -1) if ret == ret else np.full(steps, np.nan)
    return dict(kind=kind, name=name, seed=seed, score=score,
                features=np.stack([f for f, _ in trace]).astype(np.float32),
                actions=np.array([a for _, a in trace], dtype=np.int64), returns=returns.astype(np.float32))


def collect_policy(args, iteration, checkpoint, beta):
    base = DAGGER_SEED + args.demo_offset + iteration * 1_000_000
    tasks = [('exercise', s, base + 1000 * i + j, str(checkpoint), beta) for i, s in enumerate(SCENARIOS) for j in range(args.episodes)]
    tasks += [('game', 'builtin', base + 100_000 + j, str(checkpoint), beta) for j in range(args.full_games)]
    out = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        for done, result in enumerate(pool.map(rollout_task, tasks), 1):
            out.append(result)
            if done % 40 == 0:
                print(f'  jogados {done}/{len(tasks)}', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=97)
    parser.add_argument('--episodes', type=int, default=100, help='episódios do aprendiz por exercício e por iteração')
    parser.add_argument('--full-games', type=int, default=12, help='jogos completos do aprendiz por iteração')
    parser.add_argument('--initial-episodes', type=int, default=200)
    parser.add_argument('--initial-full-games', type=int, default=16)
    parser.add_argument('--iterations', type=int, default=4)
    parser.add_argument('--demo-offset', type=int, default=0)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--later-epochs', type=int, default=15)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    from core.checkpoint import save_checkpoint
    log = []
    first = argparse.Namespace(**{**vars(args), 'episodes': args.initial_episodes, 'full_games': args.initial_full_games})
    pool = collect(first)
    model, stats = train_bc(pool, args)
    for k in range(args.iterations + 1):
        path = save_checkpoint(args.out / f'iter{k}', 0, dict(model=model.state_dict(), config=dict(kind='dagger', iteration=k, seed=args.seed)), checkpoints_to_keep=1)
        last = stats['history'][-1]
        log.append(dict(iteration=k, pool_episodes=len(pool), val_accuracy=last['val_accuracy'], val_shoot_recall=last['val_shoot_recall']))
        print(f'iteração {k}: conjunto com {len(pool)} episódios, acerto na validação {last["val_accuracy"]:.3f}', flush=True)
        if k == args.iterations:
            break
        beta = BETAS[min(k, len(BETAS) - 1)]
        new = collect_policy(args, k + 1, path, beta)
        rates = {s: float(np.mean([r['score'][0] > r['score'][1] for r in new if r['name'] == s])) for s in SCENARIOS}
        print(f'  jogadas do aprendiz (beta {beta}), taxa de gols: {rates}', flush=True)
        log[-1].update(next_beta=beta, next_rollout_scoring=rates)
        pool += new
        model, stats = train_bc(pool, args, init=model.state_dict(), epochs=args.later_epochs)
    (args.out / 'dagger_summary.json').write_text(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()}, iterations=log), indent=2))


if __name__ == '__main__':
    main()
