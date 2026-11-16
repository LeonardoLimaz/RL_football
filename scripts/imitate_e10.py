"""Behaviour cloning of the scripted run-and-shoot agent (E10 imitation pretraining).

    python -m scripts.imitate_e10 --out runs/e10/bc_seed97 --seed 97

1. Collect (features, action) pairs from the scripted agent, one per controlled
   player and step, in the exercises (easy, finish, approach, pass) and,
   optionally, in full games against the builtin AI.  Seeds come from a bank
   disjoint from training and evaluation.
2. Train the DB5 actor with cross-entropy on the availability-masked logits
   (only on steps where the demonstrated action was available), and the critic
   on discounted exercise returns (full games carry no return label).
3. Save a checkpoint that ``train_db5_curriculum --init bc --init-checkpoint`` loads.

Only the scripted agent's own actions are cloned; no reward or command bonus is
involved.  Everything runs on CPU.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

SCENARIOS = ('e10_easy', 'e10_finish', 'e10_approach', 'e10_pass')
DEMO_SEED = 9_300_000
GAMMA = 0.9995
SHOOT = 12


def collect_task(task):  # task seeds already include the --demo-offset
    kind, name, seed = task
    from arena.agents import BuiltinAI
    from arena.match import _make_engine, play_match
    from scripts.eval_e10_agents import make_agent
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures()
    agent = make_agent('scripted', seed)
    agent.trace = []
    try:
        if kind == 'exercise':
            env = _make_engine(4, 0, seed, name, False, None)
            try:
                obs = env.reset(); agent.reset(); done = False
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
            ret = float('nan')
            score = None
    finally:
        agent.close()
    steps = len(agent.trace)
    features = np.stack([f for f, _ in agent.trace]).astype(np.float32)          # [T, 4, 133]
    actions = np.array([a for _, a in agent.trace], dtype=np.int64)              # [T, 4]
    returns = ret * GAMMA ** np.arange(steps - 1, -1, -1) if ret == ret else np.full(steps, np.nan)
    return dict(kind=kind, name=name, seed=seed, score=score, features=features, actions=actions, returns=returns.astype(np.float32))


def collect(args):
    base = DEMO_SEED + args.demo_offset
    tasks = [('exercise', s, base + 1000 * i + j) for i, s in enumerate(SCENARIOS) for j in range(args.episodes)]
    tasks += [('game', 'builtin', base + 100_000 + j) for j in range(args.full_games)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        for done, result in enumerate(pool.map(collect_task, tasks), 1):
            results.append(result)
            if done % 40 == 0:
                print(f'  collected {done}/{len(tasks)}', flush=True)
    return results


def train_bc(results, args, init=None, epochs=None):
    import torch
    from networks.db5_ippo import DB5Policy
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    features = np.concatenate([r['features'].reshape(-1, 133) for r in results])
    actions = np.concatenate([r['actions'].reshape(-1) for r in results])
    returns = np.concatenate([np.repeat(r['returns'], 4) for r in results])
    group = np.concatenate([np.full(r['actions'].size, i) for i, r in enumerate(results)])
    available = features[np.arange(len(actions)), actions] > 0.5          # demonstrated action was available
    keep = available
    features, actions, returns, group = features[keep], actions[keep], returns[keep], group[keep]
    # validation = whole episodes held out, so neighbouring steps never leak across the split
    held = rng.random(len(results)) < 0.1
    val = held[group]
    train_x, train_y, train_r = (torch.from_numpy(a[~val]) for a in (features, actions, returns))
    val_x, val_y = torch.from_numpy(features[val]), torch.from_numpy(actions[val])
    labelled = ~torch.isnan(train_r)
    mean, std = float(train_r[labelled].mean()), float(train_r[labelled].std().clamp(min=0.5))
    model = DB5Policy()
    if init is not None:
        model.load_state_dict(init)
    model.value_mean.fill_(mean); model.value_second.fill_(mean ** 2 + std ** 2); model.value_std.fill_(std)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    for epoch in range(epochs or args.epochs):
        order = torch.randperm(len(train_y))
        total = 0.0
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            logits = model(train_x[idx])
            loss = torch.nn.functional.cross_entropy(logits, train_y[idx])
            target = (train_r[idx] - mean) / std
            ok = ~torch.isnan(target)
            if ok.any():
                loss = loss + 0.5 * ((model.normalized_value(train_x[idx])[ok] - target[ok]) ** 2).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += float(loss) * len(idx)
        with torch.no_grad():
            predicted = model(val_x).argmax(-1)
            accuracy = float((predicted == val_y).float().mean())
            shoot = val_y == SHOOT
            recall = float((predicted[shoot] == SHOOT).float().mean()) if shoot.any() else float('nan')
        history.append(dict(epoch=epoch, loss=total / len(order), val_accuracy=accuracy, val_shoot_recall=recall))
        print(f'epoch {epoch:2d} loss {total / len(order):.4f} val acc {accuracy:.3f} shoot recall {recall:.3f}', flush=True)
    stats = dict(samples=int(len(actions)), train=int((~val).sum()), val=int(val.sum()), shoot_fraction=float((actions == SHOOT).mean()),
                 dropped_unavailable=int((~available).sum()), value_mean=mean, value_std=std, history=history)
    return model, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=97)
    parser.add_argument('--episodes', type=int, default=150, help='scripted episodes per exercise')
    parser.add_argument('--full-games', type=int, default=0, help='scripted full games vs builtin')
    parser.add_argument('--demo-offset', type=int, default=0, help='shifts the demonstration seed bank (one per BC seed)')
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = collect(args)
    wins = {s: float(np.mean([r['score'][0] > r['score'][1] for r in results if r['name'] == s])) for s in SCENARIOS}
    print('scripted success in the demos:', wins, flush=True)
    model, stats = train_bc(results, args)
    from core.checkpoint import save_checkpoint
    path = save_checkpoint(args.out, 0, dict(model=model.state_dict(), config=dict(kind='bc', episodes=args.episodes,
                           full_games=args.full_games, seed=args.seed, lr=args.lr, epochs=args.epochs)), checkpoints_to_keep=1)
    (args.out / 'bc_summary.json').write_text(json.dumps(dict(args={k: str(v) for k, v in vars(args).items()},
                                                              scripted_success=wins, **stats), indent=2))
    print('saved', path)


if __name__ == '__main__':
    main()
