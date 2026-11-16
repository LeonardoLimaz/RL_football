"""Unattended E10 confirmation round (see docs/experimento-e10.md, 'Rodada de confirmação').

Steps, all decided in advance:
 1. wait for the diagnostics (logs/e10_diagnostics.log contains DIAG_DONE);
 2. pick the training setup by the fixed rule (best diagnostic >= 0.35 else E8 defaults);
 3. per seed, train control and curriculum (thresholds v2) side by side, until DEADLINE_H;
 4. evaluate the final checkpoints (argmax and sampled) and aggregate across seeds.

Local only: this script never pushes and never touches GitHub.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/e10/overnight'
SEEDS = [113, 167, 211, 307, 401]
STEPS = 524288
DEADLINE_H = 3.8           # no new seed pair is started after this many hours
THRESHOLD = 0.35           # fixed selection rule (docs/experimento-e10.md)
BASELINE = 0.211
DIAGS = {                  # run name -> trainer flags
    'd1_lr2e-3': ['--lr', '0.002'],
    'd2_eps1e-8': ['--adam-eps', '1e-8'],
    'd3_ent1e-3': ['--entropy-coef', '0.001'],
    'd4_scratch': ['--init', 'scratch'],
    'd5_lr2e-3_eps1e-8': ['--lr', '0.002', '--adam-eps', '1e-8'],
}
T0 = time.time()


def log(message):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f'[{time.strftime("%H:%M:%S")} +{(time.time() - T0) / 3600:.2f}h] {message}'
    print(line, flush=True)
    with (OUT / 'driver.log').open('a') as stream:
        stream.write(line + '\n')


def last_quarter_rate(run):
    path = ROOT / f'runs/e10/diag_{run}_seed97/episodes.jsonl'
    if not path.exists():
        return None
    wins = [int(r['score'][0] > r['score'][1]) for r in map(json.loads, path.read_text().splitlines())]
    return float(np.mean(wins[3 * len(wins) // 4:])) if len(wins) >= 40 else None


def choose_setup():
    rates = {name: last_quarter_rate(name) for name in DIAGS}
    valid = {k: v for k, v in rates.items() if v is not None}
    best = max(valid, key=valid.get) if valid else None
    chosen = DIAGS[best] if best and valid[best] >= THRESHOLD else []
    decision = dict(rates=rates, baseline=BASELINE, threshold=THRESHOLD, best=best,
                    chosen=best if chosen else 'E8 defaults', flags=chosen)
    (OUT / 'setup_decision.json').write_text(json.dumps(decision, indent=2))
    log(f'setup decision: {json.dumps(decision)}')
    return chosen


def train(arm, seed, setup):
    run = f'runs/e10/night_{arm}_seed{seed}'
    if (ROOT / run / 'status.json').exists() and json.loads((ROOT / run / 'status.json').read_text()).get('state') == 'completed':
        return None
    cmd = ['docker', 'compose', 'run', '--rm', '-T', 'gfootball', 'python', '-m', 'scripts.train_db5_curriculum',
           '--run', run, '--arm', arm, '--seed', str(seed), '--steps', str(STEPS), '--workers', '4', '--device', 'cpu',
           '--eval-every', '262144', '--eval-seeds', '2', '--final-eval-seeds', '4'] + setup
    if arm == 'curriculum':
        cmd += ['--thresholds', 'v2']
    logfile = (ROOT / f'logs/e10_night_{arm}_seed{seed}.log').open('a')
    return subprocess.Popen(cmd, cwd=ROOT, stdout=logfile, stderr=subprocess.STDOUT)


def run_pair(seed, setup):
    procs = [p for p in (train('control', seed, setup), train('curriculum', seed, setup)) if p]
    codes = [p.wait() for p in procs]
    done = all(json.loads((ROOT / f'runs/e10/night_{a}_seed{seed}/status.json').read_text()).get('state') == 'completed'
               for a in ('control', 'curriculum') if (ROOT / f'runs/e10/night_{a}_seed{seed}/status.json').exists())
    log(f'seed {seed}: exit codes {codes}, completed={done}')
    return done


def evaluate(seeds):
    args = ['--candidate', 'scripted=scripted',
            '--candidate', 'e8_argmax=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:argmax']
    for s in seeds:
        for arm in ('control', 'curriculum'):
            ckpt = f'runs/e10/night_{arm}_seed{s}/milestones/checkpoint_gs{STEPS}.pt'
            if not (ROOT / ckpt).exists():
                continue
            for mode in ('argmax', 'sample'):
                args += ['--candidate', f'{arm}_s{s}_{mode}=ckpt:{ckpt}:{mode}']
    cmd = ['docker', 'compose', 'run', '--rm', '-T', 'gfootball', 'python', '-m', 'scripts.eval_e10_agents',
           '--out', 'results/e10/overnight/eval', '--workers', '5', '--exercise-episodes', '30', '--full-games', '8'] + args
    log('evaluating final checkpoints')
    with (ROOT / 'logs/e10_night_eval.log').open('a') as stream:
        return subprocess.call(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)


def aggregate(seeds):
    summary = json.loads((OUT / 'eval/summary.json').read_text())['summary']
    report = {}
    for mode in ('argmax', 'sample'):
        variants = {}
        for arm in ('control', 'curriculum'):
            paths = []
            for s in seeds:
                entry = summary.get(f'{arm}_s{s}_{mode}', {}).get('game_vs_builtin')
                if entry is None:
                    break
                path = OUT / 'agg' / f'{arm}_{mode}_s{s}.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({'builtin': entry}))
                paths.append(str(path))
            else:
                variants[arm] = paths
        if len(variants) == 2:
            sys.path.insert(0, str(ROOT))
            from scripts.aggregate_seeds import aggregate as agg, markdown
            result = agg(variants, 'builtin', 'score')
            report[mode] = result
            (OUT / f'aggregate_{mode}.md').write_text(markdown(result))
    (OUT / 'aggregate.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    log(f'driver started; seeds {SEEDS}, {STEPS} steps per arm, deadline {DEADLINE_H}h for new seeds')
    while 'DIAG_DONE' not in (ROOT / 'logs/e10_diagnostics.log').read_text():
        time.sleep(30)
    setup = choose_setup()
    finished = []
    for seed in SEEDS:
        if (time.time() - T0) / 3600 > DEADLINE_H:
            log(f'deadline reached before seed {seed}; stopping new seeds')
            break
        try:
            if run_pair(seed, setup):
                finished.append(seed)
        except Exception as exc:  # keep going with the next seed
            log(f'seed {seed} failed: {exc!r}')
    log(f'finished seeds: {finished}')
    if finished:
        code = evaluate(finished)
        log(f'evaluation exit code {code}')
        try:
            log('aggregate: ' + json.dumps({m: dict(seeds=r['seeds'], warning=r['warning'], paired=r['paired_vs_first']) for m, r in aggregate(finished).items()}))
        except Exception as exc:
            log(f'aggregation failed: {exc!r}')
    log('DONE')


if __name__ == '__main__':
    main()
