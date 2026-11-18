"""Avaliador do E10: exercícios (retenção e solucionabilidade) e jogos completos, em argmax ou amostragem.

Os candidatos são dados como NOME=ESPECIFICAÇÃO:

* ``scripted``                         agente de regras "corre e chuta" (o exercício tem solução?)
* ``scripted_v2``                      agente de regras v2: também passa sob pressão, desvia e apoia (scripts/scripted_e10.py)
* ``ckpt:<caminho>.pt:argmax|sample``  checkpoint de treino do DB5, com ações determinísticas ou amostradas

    python -m scripts.eval_e10_agents --out results/e10/eval
        --candidate e8=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:argmax
        --candidate e8_sample=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:sample
        --candidate scripted=scripted --exercise-episodes 40 --full-games 12

Os exercícios usam um banco de seeds disjunto do treino. Os intervalos são de Wilson 95% sobre
episódios de UMA política: medem o ruído da avaliação, não o ruído entre seeds de treino.
O resultado de cada tarefa fica em cache, então uma execução interrompida retoma de onde parou.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

EXERCISES = ('e10_easy', 'e10_finish', 'e10_approach', 'e10_pass')
EXERCISE_SEED = 9_100_000
GAME_SEED = 9_200_000
SHOOT_X = 0.70
DIRECTIONS = np.array([[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]], float)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]


def direction(delta):
    """Ação 1..8 do GRF cuja direção da bússola melhor corresponde a ``delta``."""
    return int((DIRECTIONS @ np.asarray(delta, float)).argmax()) + 1


def wilson(k, n, z=1.96):
    if n == 0:
        return [float('nan'), float('nan')]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def make_agent(spec, seed):
    from arena.agents import BaseAgent
    from core.db5_encoder import encode_raw

    class Counting(BaseAgent):
        """Contabilidade comum: ações escolhidas e contadores de posse e de oportunidades."""
        controlled_players = 4

        def __init__(self, name):
            self.name = name
            self.actions = Counter()
            self.counters = Counter()
            self.trace = None  # lista -> (features, ações) por passo, para os dados de imitação

        def act(self, observations):
            features = encode_raw(observations)
            actions = [int(a) for a in self.decide(observations, features)]
            if self.trace is not None:
                self.trace.append((features.copy(), list(actions)))
            self.actions.update(actions)
            for i, (o, a) in enumerate(zip(observations, actions)):
                if o['ball_owned_team'] == 0 and o['ball_owned_player'] == o['active']:
                    c = self.counters
                    c['owned_steps'] += 1
                    c['advanced_owned_steps'] += int(o['ball'][0] >= .64 and abs(o['ball'][1]) <= .27)
                    c['pass_opportunities'] += int(features[i, 9:12].sum() > 0)
                    c['shot_opportunities'] += int(features[i, 12] > 0)
                    c['owned_pass_commands'] += int(a in (9, 10, 11))
                    c['owned_shot_commands'] += int(a == 12)
            return actions

    class Scripted(Counting):
        def decide(self, raw, features):
            out = []
            for o in raw:
                me = np.asarray(o['left_team'][o['active']], float)
                ball = np.asarray(o['ball'][:2], float)
                if o['ball_owned_team'] == 0 and o['ball_owned_player'] == o['active']:
                    out.append(12 if ball[0] >= SHOOT_X else direction(np.array([1.0, 0.0]) - me))
                else:
                    out.append(direction(ball - me))
            return out

    class Policy(Counting):
        def __init__(self, name, path, mode, seed):
            super().__init__(name)
            import torch
            from core.checkpoint import load_checkpoint
            from networks.db5_ippo import DB5Policy
            torch.set_num_threads(1)
            self.torch, self.mode = torch, mode
            self.model = DB5Policy().eval()
            self.model.load_state_dict(load_checkpoint(Path(path))['algorithm']['model'])
            self.generator = torch.Generator().manual_seed(int(seed))

        def decide(self, raw, features):
            with self.torch.inference_mode():
                logits = self.model(self.torch.from_numpy(features))
                if self.mode == 'argmax':
                    return logits.argmax(-1).tolist()
                return self.torch.multinomial(logits.softmax(-1), 1, generator=self.generator).squeeze(-1).tolist()

    class ScriptedV2(Counting):
        """Agente de regras v2 (scripts/scripted_e10.py): também passa sob pressão, desvia e apoia."""

        def decide(self, raw, features):
            from scripts.scripted_e10 import decide_v2
            return decide_v2(raw)

    if spec == 'scripted':
        return Scripted('scripted')
    if spec == 'scripted_v2':
        return ScriptedV2('scripted_v2')
    kind, path, mode = spec.split(':')
    if kind != 'ckpt' or mode not in ('argmax', 'sample'):
        raise ValueError(f'Especificação de candidato inválida: {spec}')
    return Policy(Path(path).stem, path, mode, seed)


def run_task(task):
    """Um episódio de exercício ou um jogo completo; devolve um registro serializável em JSON."""
    kind, spec, scenario_or_opponent, seed, side = task
    from arena.agents import BuiltinAI, make_agent as arena_agent
    from arena.match import _make_engine, play_match
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures()
    agent = make_agent(spec, seed)
    try:
        if kind == 'exercise':
            env = _make_engine(4, 0, seed, scenario_or_opponent, False, None)
            try:
                obs = env.reset(); agent.reset(); done = False; steps = 0; best_x = -1.0
                while not done:
                    obs, _, done, _ = env.step(agent.act(obs)); steps += 1
                    best_x = max(best_x, float(obs[0]['ball'][0]))
                score = [int(v) for v in obs[0]['score']]
            finally:
                env.close()
            return dict(kind=kind, scenario=scenario_or_opponent, seed=seed, goals_for=score[0], goals_against=score[1],
                        steps=steps, max_ball_x=best_x, success=int(score[0] > score[1]),
                        counters=dict(agent.counters), actions=dict(agent.actions))
        opponent = BuiltinAI() if scenario_or_opponent == 'builtin' else arena_agent(scenario_or_opponent, seed=seed + 17)  # 'random' ou uma pasta de submissão
        try:
            result = play_match(agent, opponent, seed=seed) if side == 'left' else play_match(opponent, agent, seed=seed)
        finally:
            opponent.close()
        if result.forfeit:
            raise RuntimeError(result.summary())
        gf, ga = (result.goals_left, result.goals_right) if side == 'left' else (result.goals_right, result.goals_left)
        return dict(kind=kind, opponent=scenario_or_opponent, seed=seed, side=side, goals_for=gf, goals_against=ga,
                    counters=dict(agent.counters), actions=dict(agent.actions))
    finally:
        agent.close()


def summarize(records):
    out = {}
    for scenario in EXERCISES:
        rows = [r for r in records if r['kind'] == 'exercise' and r['scenario'] == scenario]
        if rows:
            k = sum(r['success'] for r in rows)
            out[scenario] = dict(episodes=len(rows), scored=k, rate=k / len(rows), wilson95=wilson(k, len(rows)),
                                 mean_steps=float(np.mean([r['steps'] for r in rows])),
                                 mean_max_ball_x=float(np.mean([r['max_ball_x'] for r in rows])))
    games = [r for r in records if r['kind'] == 'game']
    for opponent in sorted({r['opponent'] for r in games}):
        rows = [r for r in games if r['opponent'] == opponent]
        wins = sum(r['goals_for'] > r['goals_against'] for r in rows)
        draws = sum(r['goals_for'] == r['goals_against'] for r in rows)
        counters = Counter()
        for r in rows:
            counters.update(r['counters'])
        out[f'game_vs_{opponent}'] = dict(games=len(rows), wins=wins, draws=draws, losses=len(rows) - wins - draws,
            goals_for=sum(r['goals_for'] for r in rows), goals_against=sum(r['goals_against'] for r in rows),
            score=(wins + .5 * draws) / len(rows), counters=dict(counters))
    actions = Counter()
    for r in records:
        actions.update({int(k): v for k, v in r['actions'].items()})
    total = sum(actions.values()) or 1
    out['top_actions'] = {int(a): round(c / total, 3) for a, c in actions.most_common(4)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--candidate', action='append', required=True, metavar='NAME=SPEC')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--exercise-episodes', type=int, default=40)
    parser.add_argument('--full-games', type=int, default=0, help='seeds por lado contra o builtin (0 = pula)')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--opponent', action='append', default=None, help='oponente dos jogos: builtin, random ou uma pasta de submissão (repetível; padrão builtin)')
    args = parser.parse_args()
    candidates = dict(c.split('=', 1) for c in args.candidate)
    tasks = []
    for name, spec in candidates.items():
        for scenario in EXERCISES:
            tasks += [(name, ('exercise', spec, scenario, EXERCISE_SEED + i, 'left')) for i in range(args.exercise_episodes)]
        tasks += [(name, ('game', spec, opponent, GAME_SEED + i, side)) for opponent in (args.opponent or ['builtin'])
                  for i in range(args.full_games) for side in ('left', 'right')]
    args.out.mkdir(parents=True, exist_ok=True)
    records = {name: [] for name in candidates}
    pending = []
    for index, (name, task) in enumerate(tasks):
        cache = args.out / name / f"{task[0]}_{task[2].replace('/', '_')}_{task[3]}_{task[4]}.json"
        if cache.exists():
            records[name].append(json.loads(cache.read_text()))
        else:
            pending.append((name, task, cache))
    print(f'{len(tasks)} tarefas, {len(pending)} pendentes', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        futures = {pool.submit(run_task, task): (name, cache) for name, task, cache in pending}
        for done, future in enumerate(as_completed(futures), 1):
            name, cache = futures[future]
            record = future.result()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(record))
            records[name].append(record)
            if done % 20 == 0:
                print(f'  {done}/{len(pending)}', flush=True)
    summary = {name: summarize(rows) for name, rows in records.items()}
    (args.out / 'summary.json').write_text(json.dumps(dict(candidates=candidates, summary=summary), indent=2))
    for name, s in summary.items():
        print(f'\n== {name}  ({candidates[name]})')
        for key, v in s.items():
            if key.startswith('e10_'):
                print(f"  {key:13s} gols {v['scored']}/{v['episodes']} = {v['rate']:.2f}  IC95 [{v['wilson95'][0]:.2f}, {v['wilson95'][1]:.2f}]  passos {v['mean_steps']:.0f}  x máx {v['mean_max_ball_x']:.2f}")
            elif key.startswith('game_'):
                c = v['counters']
                print(f"  {key:20s} {v['wins']}V {v['draws']}E {v['losses']}D gols {v['goals_for']}-{v['goals_against']} score {v['score']:.3f}"
                      f"  posse avançada {c.get('advanced_owned_steps', 0)}  oport. chute {c.get('shot_opportunities', 0)}  cmd chute {c.get('owned_shot_commands', 0)}")
        print('  ações mais usadas:', s['top_actions'])


if __name__ == '__main__':
    main()
