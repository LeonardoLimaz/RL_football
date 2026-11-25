"""Teach defensive cover by paired continuation of the existing mixed-arm control."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import multiprocessing as mp

import numpy as np
import torch
import yaml

from core.file_io import atomic_write_json
from arena.agents import InProcessAgent
from arena.match import play_match
from scripts.analyze_template_goals import analyze_trace
from scripts.defensive_cover import AfterLoss
from scripts.evaluate_population import fingerprint
from scripts.replay_template_goals import KEYS
from scripts.run_abc import run_module
from scripts.run_opponent_study import BC_CHECKPOINT, ORIGINAL, freeze_rules, read
from scripts.db5_runtime import sha

CONTROL = Path('runs/opponent-study/seed167/mixed')
ROOT = Path('runs/cover-study/seed167')
GUIDED = ROOT / 'guided'
TEMPLATE = 'arena/template'
TEST_SEEDS = range(16200000, 16200012)


def verify_control(cfg):
    control = yaml.safe_load((CONTROL / 'config.yml').read_text())
    if read(CONTROL / 'status.json')['state'] != 'completed' or read(CONTROL / 'final_check.json')['verdict'] != 'PASS':
        raise ValueError('Complete the paired opponent-study control first')
    expected = {k: v for k, v in cfg.items() if k not in ('cover_coef', 'source_sha256')}
    if expected != {k: v for k, v in control.items() if k != 'source_sha256'}:
        raise ValueError('Control and intervention have different training or selection settings')
    for name, digest in control['source_sha256'].items():
        if name not in ('scripts/train_db5.py', 'scripts/db5_runtime.py') and cfg['source_sha256'][name] != digest:
            raise ValueError(f'Changed control dependency: {name}')


def measure(task):
    candidate, seed, side, probe = task
    torch.set_num_threads(1)
    frames, labels = [], Counter()
    coach = AfterLoss()

    class Tracked(InProcessAgent):
        def act(self, raw):
            actions = super().act(raw)
            frames.append(tuple(np.array(raw[0][k], copy=True) for k in KEYS))
            if probe:
                targets = coach.targets(raw)
                n = sum(a >= 0 for a in targets)
                if n:
                    assert n <= 2 and raw[0]['game_mode'] == 0 and raw[0]['ball_owned_team'] == 1
                    labels['frames'] += 1
                    labels['two_players'] += int(n == 2)
                    labels['different_actions'] += int(len(set(a for a in targets if a >= 0)) > 1)
            return actions

    a, b = Tracked(candidate), InProcessAgent(TEMPLATE)
    try:
        pair = (a, b) if side == 'left' else (b, a)
        result = play_match(*pair, seed=seed)
    finally:
        a.close()
        b.close()
    if result.forfeit:
        raise RuntimeError(result.summary())
    score = [result.goals_left, result.goals_right]
    if side == 'right':
        score.reverse()
    data = {k: np.stack(v) for k, v in zip(KEYS, zip(*frames))}
    data.update(final_score=score, seed=seed, side=side)
    _, attacks = analyze_trace(data, candidate)
    entries = [r for r in attacks if 'entry_frame' in r]
    return dict(candidate=candidate, seed=seed, side=side, goals_for=score[0], goals_against=score[1],
                entries=len(entries), uncovered=sum(r['defenders'] == 0 for r in entries), labels=dict(labels))


def fresh_test(candidates):
    folder = ROOT / 'fresh-test'
    folder.mkdir(exist_ok=True)
    schedule = dict(seeds=list(TEST_SEEDS), sides=['left', 'right'], opponents=[TEMPLATE],
                    candidates=candidates, hashes={p: fingerprint(p) for p in {*candidates.values(), TEMPLATE}},
                    measurement={p: sha(p) for p in ('scripts/run_cover_study.py','scripts/analyze_template_goals.py')})
    manifest = folder / 'schedule.json'
    if manifest.exists() and read(manifest) != schedule:
        raise ValueError('Fresh evaluation inputs changed')
    atomic_write_json(manifest, schedule)
    summaries = {}
    with ProcessPoolExecutor(4, mp_context=mp.get_context('spawn')) as pool:
        for path in dict.fromkeys(candidates.values()):
            matches = folder / next(k for k,v in candidates.items() if v == path)
            matches.mkdir(exist_ok=True)
            pending, rows = {}, []
            for seed in TEST_SEEDS:
                for side in schedule['sides']:
                    dest = matches / f'{seed}-{side}.json'
                    if dest.exists():
                        row = read(dest)
                        if (row['candidate'],row['seed'],row['side']) != (path,seed,side):
                            raise ValueError(f'Wrong cached match: {dest}')
                        rows.append(row)
                    else:
                        pending[pool.submit(measure,(path,seed,side,False))] = dest
            from concurrent.futures import as_completed
            for future in as_completed(pending):
                row = future.result()
                atomic_write_json(pending[future],row)
                rows.append(row)
            summaries[path] = dict(games=len(rows), wins=sum(r['goals_for']>r['goals_against'] for r in rows),
                                   draws=sum(r['goals_for']==r['goals_against'] for r in rows),
                                   **{k:sum(r[k] for r in rows) for k in ('goals_for','goals_against','entries','uncovered')})
    return {label:summaries[path] for label,path in candidates.items()}


def main():
    from scripts.train_db5 import lock_run
    ROOT.mkdir(parents=True, exist_ok=True)
    with lock_run(ROOT):
        probe_file = ROOT / 'probe.json'
        freeze_rules()
        if not probe_file.exists():
            probe = measure((ORIGINAL.as_posix(), 15000000, 'left', True))
            expected = read(CONTROL/'evaluations/gs0/match_1_15000000_left.json')
            if ([probe[k] for k in ('goals_for','goals_against')] != [expected[k] for k in ('goals_for','goals_against')]
                    or not probe['labels'].get('different_actions')):
                raise ValueError('Real-match guidance probe failed')
            atomic_write_json(probe_file,probe)
        print('Sinal defensivo verificado:', read(probe_file)['labels'], flush=True)
        run_module('train_db5','--config','configs/abc.yml','--critic','mappo','--abc-bc',BC_CHECKPOINT,
                   '--opponent-study','mixed','--defensive-guidance','--seed',167,'--run',GUIDED)
        if not (GUIDED/'status.json').exists() or read(GUIDED/'status.json')['state'] != 'completed':
            return
        candidates = {'original': ORIGINAL.as_posix()}
        for label, run in [('control',CONTROL),('guided',GUIDED)]:
            best = read(run/'best.json')
            candidates[label+'_final'] = (run/'snapshots/gs393216').as_posix()
            candidates[label+'_selected'] = best['submission'] if best['global_step'] else ORIGINAL.as_posix()
        fresh = fresh_test(candidates)
        def improves(a,b):
            return a['uncovered'] < b['uncovered'] and a['goals_against'] < b['goals_against'] and a['goals_for'] >= b['goals_for']
        atomic_write_json(ROOT/'comparison.json',dict(candidates=candidates, fresh_template=fresh,
            final_beats_paired_control=improves(fresh['guided_final'],fresh['control_final']),
            selected_beats_original=improves(fresh['guided_selected'],fresh['original']),
            panel={label:read(run/'evaluations/final_gs393216/summary.json') for label,run in [('control',CONTROL),('guided',GUIDED)]}))
        print('Comparação salva:',ROOT/'comparison.json',flush=True)


if __name__ == '__main__':
    main()
