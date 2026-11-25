"""Collect paired old/new defensive labels with the frozen cover-study policy."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import play_match
from core.db5_encoder import encode_raw
from scripts.defensive_cover import AfterLoss
from scripts.scripted_e10 import direction
from scripts.evaluate_population import fingerprint
from core.file_io import atomic_write_json


ROOT = Path('runs/role-switch/seed167')
SOURCE = Path('runs/cover-study/seed167/guided')
BASE = (SOURCE/'snapshots/gs393216').as_posix()
TEMPLATE = 'arena/template'


def paired_targets(raw, coach):
    old = coach.targets(raw)
    obs = raw[0]
    if not coach.defending or obs['ball_owned_team'] != 1 or obs['ball'][0] > -.50:
        return None
    ids = np.array([o['active'] for o in raw])
    positions = obs['left_team'][ids]
    ball = np.array(obs['ball'][:2])
    field = [i for i,p in enumerate(ids) if obs['left_team_roles'][p] != 0]
    distances = np.linalg.norm(positions-ball,axis=1)
    press = min(field,key=lambda i:(distances[i],ids[i]))
    goal = np.array([-.98,0.])-ball
    anchor = ball + goal * min(.65,.25/max(1e-6,np.linalg.norm(goal)))
    cover = min((i for i in field if i!=press),key=lambda i:(np.linalg.norm(positions[i]-anchor),ids[i]))
    if (positions[press,0] <= ball[0] or positions[cover,0] > ball[0] or
            distances[cover] > .18 or abs(positions[cover,1]-ball[1]) > .12):
        return None
    new = [-1]*len(raw)
    if distances[cover] > .015:
        new[cover] = direction(ball-positions[cover])
    if np.linalg.norm(anchor-positions[press]) > .035:
        new[press] = direction(anchor-positions[press])
    else:
        new[press] = 14 if any(raw[press]['sticky_actions'][:8]) else 0
    return old, new


def collect(task):
    seed,side = task
    dest = ROOT/'data'/f'{seed}-{side}.npz'
    if dest.exists():
        return
    torch.set_num_threads(1)
    coach = AfterLoss()
    samples, old_labels, new_labels, anchors = [], [], [], []
    steps = 0

    class Collector(InProcessAgent):
        def act(self, raw):
            nonlocal steps
            pair = paired_targets(raw,coach)
            if steps % 12 == 0 or pair is not None:
                x = encode_raw(raw)
                if steps % 12 == 0:
                    anchors.extend(x)
                if pair is not None:
                    for i,(old,new) in enumerate(zip(*pair)):
                        if old>=0 and new>=0 and x[i,old]>.5 and x[i,new]>.5:
                            samples.append(x[i])
                            old_labels.append(old)
                            new_labels.append(new)
            steps += 1
            return super().act(raw)

    a,b=Collector(BASE),InProcessAgent(TEMPLATE)
    try:
        result=play_match(*( (a,b) if side=='left' else (b,a) ),seed=seed)
        if result.forfeit: raise RuntimeError(result.summary())
    finally:
        a.close()
        b.close()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=np.array(samples,dtype=np.float32).reshape(-1,133),old=np.array(old_labels,dtype=np.int64),
                        new=np.array(new_labels,dtype=np.int64),anchors=np.asarray(anchors))
    tmp.replace(dest)
    print(dest.stem,len(samples),flush=True)


def main():
    (ROOT/'data').mkdir(exist_ok=True,parents=True)
    plan=dict(base=BASE,base_hash=fingerprint(BASE),opponent_hash=fingerprint(TEMPLATE),
              train=list(range(17000000,17000008)),validation=[17000100,17000101],sides=['left','right'])
    p=ROOT/'data/plan.json'
    if p.exists() and json.loads(p.read_text()) != plan:
        raise ValueError('Dataset inputs changed')
    atomic_write_json(p,plan)
    tasks=[(s,side) for s in plan['train']+plan['validation'] for side in plan['sides']]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(collect,tasks))
    atomic_write_json(ROOT/'data/complete.json',dict(matches=len(tasks)))


if __name__=='__main__':
    main()
