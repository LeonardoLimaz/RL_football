"""Evaluate already selected Front C candidates alongside the sequential study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

from scripts.evaluate_population import evaluate, fingerprint
from scripts.front_c_train import Paused
from scripts.run_front_c import read
from scripts.train_db5 import lock_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/front_c'))
    parser.add_argument('--panels', type=int, default=2)
    args = parser.parse_args()
    if args.panels < 1:
        parser.error('--panels must be positive')
    root = args.root
    plan = read(root / 'plan.json')
    cfg = plan['config']
    stop = root / 'STOP'
    candidates = []
    for seed in cfg['seeds']:
        for arm in ('C0', 'C1', 'C2'):
            entry = read(root / 'study' / f'seed{seed}' / arm / 'selection.json')
            candidates.extend(entry[label]['submission'] for label in ('best', 'last'))
    opponents = ['builtin', *plan['bootstrap']['opponents'], 'random', cfg['held_out']]
    seeds = list(range(8300000, 8300000 + cfg['test_seed_count']))
    staging = root / 'parallel-test'
    staging.mkdir(exist_ok=True)
    bank = root / 'games' / 'test'
    bank.mkdir(parents=True, exist_ok=True)

    def panel(candidate):
        key = hashlib.sha256((candidate + ':' + fingerprint(candidate)).encode()).hexdigest()[:24]
        target = bank / key
        if target.exists() or stop.exists():
            return
        work = staging / key
        evaluate(candidate, opponents, seeds, work, cfg['eval_workers'], stop)
        # Only publish a complete schedule. If the main runner started it in the
        # meantime, it owns that directory and will finish its own fixtures.
        try:
            if not target.exists():
                work.rename(target)
        except OSError:
            if not target.exists():
                raise
        print(candidate, flush=True)

    with lock_run(staging), ThreadPoolExecutor(max_workers=args.panels) as pool:
        try:
            list(pool.map(panel, reversed(list(dict.fromkeys(candidates)))))
        except Paused:
            print('Paused during evaluation', flush=True)


if __name__ == '__main__':
    main()
