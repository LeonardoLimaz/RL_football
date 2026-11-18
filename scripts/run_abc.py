"""Inspect the ABC pilot by default. Use --train explicitly to execute it."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from core.file_io import atomic_write_json
from scripts.integration_abc import PACKAGE, fixed_pool


def run_module(name, *arguments):
    subprocess.run([sys.executable, '-u', '-m', 'scripts.' + name,
                    *(str(arg) for arg in arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--root', type=Path, default=Path('runs/abc'))
    parser.add_argument('--seed', type=int, default=113, help='Paired RL seed')
    args = parser.parse_args()
    pool = fixed_pool()
    print('BC seed 97 -> IPPO / MAPPO, seed', args.seed, 'pool', pool, flush=True)
    print('CUDA:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'unavailable')
    if not args.train:
        return
    if not torch.cuda.is_available():
        parser.error('Training requires CUDA inside the container')
    from scripts.train_db5 import lock_run
    args.root.mkdir(parents=True, exist_ok=True)
    with lock_run(args.root):
        execute(args.root, args.seed, pool)


def execute(root, seed, pool):
    bc = root / 'bc97'
    checkpoint = bc / 'checkpoint_gs0.pt'
    if not (bc / 'bc_summary.json').exists():
        run_module('imitate_e10', '--out', bc, '--seed', 97, '--episodes', 200,
                   '--full-games', 16, '--epochs', 30, '--workers', 4)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    baseline = bc / 'submission'
    run_module('export_e10', '--checkpoint', checkpoint, '--out', baseline, '--full-matches')
    arms = {}
    for critic in ('ippo', 'mappo'):
        run = root / f'seed{seed}' / critic
        run_module('train_db5', '--config', 'configs/abc.yml', '--abc-bc', checkpoint,
                   '--critic', critic, '--run', run, '--seed', seed)
        status = json.loads((run / 'status.json').read_text()) if (run / 'status.json').exists() else {}
        if status.get('state') != 'completed':
            print('Stopped at', run, flush=True)
            return
        arms[critic] = json.loads((run / 'best.json').read_text())['submission']
    # Reuse the exact test schedule recorded by the trainer for the BC baseline.
    test = root / f'seed{seed}' / 'ippo' / 'evaluations'
    final_dir, = test.glob('final_gs*')
    schedule = final_dir / 'schedule.json'
    run_module('evaluate_population', '--candidate', baseline, '--schedule', schedule,
               '--out', root / 'bc-test', '--workers', 4)
    paths = {'bc': root / 'bc-test' / 'summary.json'}
    for critic in arms:
        paths[critic] = root / f'seed{seed}' / critic / 'evaluations' / final_dir.name / 'summary.json'
    results = {}
    for label, path in paths.items():
        scores = json.loads(path.read_text())
        results[label] = dict(panel_score=sum(scores[name]['score'] for name, _ in pool) / len(pool),
                              template=scores['arena/template']['score'],
                              against_front_c=scores[(PACKAGE / 'agent').as_posix()]['score'],
                              summary=str(path))
    atomic_write_json(root / f'seed{seed}' / 'comparison.json',
                      dict(seed=seed, candidates=dict(bc=str(baseline), **arms), results=results))


if __name__ == '__main__':
    main()
