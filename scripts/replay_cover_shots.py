"""Replay the three distinct policies in the cover study's paired template test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.football_events import FootballEventTracker
from scripts.analyze_template_goals import analyze_trace
from scripts.evaluate_population import fingerprint
from scripts.replay_template_goals import KEYS


TEST = Path('runs/cover-study/seed167/fresh-test')
OUT = TEST.parent / 'shot-diagnosis'
ARMS = ('guided_final', 'control_final', 'original')


def replay(path):
    row = json.loads(path.read_text())
    target = OUT / path.parent.name / (path.stem + '.npz')
    if target.exists():
        return
    torch.set_num_threads(1)
    candidate, opponent = InProcessAgent(row['candidate']), InProcessAgent('arena/template')
    left = row['side'] == 'left'
    nl, nr = (4, 1) if left else (1, 4)
    env = _make_engine(nl, nr, row['seed'], '5_vs_5', False, None)
    detector = FootballEventTracker()
    frames, shots, credited = [], [], []
    try:
        obs = env.reset()
        candidate.reset()
        opponent.reset()
        done = False
        while not done:
            ours, theirs = (obs[:nl], obs[nl:]) if left else (obs[nl:], obs[:nl])
            a, b = candidate.act(ours), opponent.act(theirs)
            after, _, done, _ = env.step(a+b if left else b+a)
            next_theirs = after[nl] if left else after[0]
            t = len(frames)
            events = detector.transition(theirs[0], b[0], next_theirs, t, done)
            shots.extend(e['kick_step'] for e in events
                         if e['kind']=='kick_candidate' and e['kick_kind']=='shot' and not e['ambiguous'])
            credited.extend((e['kick_step'],t+1) for e in events if e['kind']=='goal_credit_candidate')
            frames.append(tuple(np.array(ours[0][k], copy=True) for k in (*KEYS,'ball_direction')))
            obs = after
        score = np.array((obs[0] if left else obs[nl])['score'])
    finally:
        env.close()
        candidate.close()
        opponent.close()
    data = {k:np.stack(v) for k,v in zip((*KEYS,'ball_direction'),zip(*frames))}
    data.update(seed=row['seed'],side=row['side'], final_score=score,
                shots=np.array(shots,dtype=int), credited=np.array(credited,dtype=int).reshape(-1,2))
    _, attacks = analyze_trace(data,path.parent.name)
    entries = [r for r in attacks if 'entry_frame' in r]
    actual = [*map(int,score),len(entries),sum(r['defenders']==0 for r in entries)]
    if actual != [row[k] for k in ('goals_for','goals_against','entries','uncovered')]:
        raise ValueError(f'Replay mismatch {path}: {actual}')
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp = target.with_suffix('.writing.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(target)
    print(path.parent.name,path.stem,len(shots),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    schedule = json.loads((TEST/'schedule.json').read_text())
    for spec in ['arena/template',*(schedule['candidates'][arm] for arm in ARMS)]:
        if fingerprint(spec) != schedule['hashes'][spec]:
            raise ValueError(f'Policy changed: {spec}')
    paths=[TEST/arm/f'{seed}-{side}.json' for arm in ARMS for seed in schedule['seeds'] for side in schedule['sides']]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(replay,paths))
