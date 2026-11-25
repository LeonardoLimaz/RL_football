"""Replay the diagonal-support panel and locate failed forward passing conditions."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.file_io import atomic_write_json
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.run_opponent_study import read
from scripts.scripted_e10 import LANE, MIN_GAIN, OPEN, PRESSURE, SHOOT_X
from scripts.test_diagonal_support import AGENT, ARMS, OPPONENTS, REPORT as PREVIOUS, Runner, SEEDS
from scripts.summarize_pressure_pass import write_table


ROOT = Path('runs/diagonal-lane-diagnosis')
REPORT = Path('reports/diagnostico-apoio-diagonal')
STAGES = ('no_forward', 'offside', 'marked', 'carrier_close', 'corridor', 'open')
LOOKBACK = 20


def geometry(obs):
    team = np.asarray(obs['left_team'])
    origin = team[obs['active']]
    rivals = np.asarray(obs['right_team'])[np.asarray(obs['right_team_active'],dtype=bool)]
    active = np.asarray(obs['left_team_active'],dtype=bool) & (np.asarray(obs['left_team_roles'])!=0)
    active[obs['active']] = False
    targets = team[active]
    delta = targets-origin
    gains = delta[:,0]
    forward = gains>=MIN_GAIN
    rel = rivals-origin
    distance = np.linalg.norm(rel,axis=1)
    nearest = distance.min() if len(distance) else np.inf
    pressure = bool(nearest<PRESSURE)
    max_gain = float(gains.max()) if len(gains) else -2.
    if not forward.any():
        return pressure,0,False,max_gain
    line = max(0.,obs['ball'][0],np.sort(rivals[:,0])[-2]) if len(rivals)>=2 else np.inf
    legal = forward & (targets[:,0]<=line)
    if not legal.any():
        return pressure,1,False,max_gain
    free = legal & (np.all(np.linalg.norm(targets[:,None,:]-rivals[None,:,:],axis=2)>=OPEN,axis=1))
    if not free.any():
        return pressure,2,False,max_gain
    vectors = delta[free]
    along = np.clip((vectors @ rel.T) / np.sum(vectors*vectors,axis=1)[:,None],0,1)
    clearance = np.linalg.norm(rel[None,:,:]-along[:,:,None]*vectors[:,None,:],axis=2)
    if np.any(np.all(clearance>=LANE,axis=1)):
        return pressure,5,False,max_gain
    # Preserve the receiver marking and offside checks. Drop only close-to-carrier
    # rivals from the corridor test, to separate an origin veto from a second blocker.
    if nearest<LANE:
        rescued = bool(np.any(np.all(clearance[:,distance>=LANE]>=LANE,axis=1)))
        return pressure,3,rescued,max_gain
    return pressure,4,False,max_gain


def new_possession(step):
    return dict(start=step,pressure_step=-1,pressure_frames=0,best_stage=-1,onset_stage=-1,
                onset_history=0,early_open=False,early_lead=0,origin_relaxed=False,
                max_gain=-2.,first_ahead=-1,first_eligible=-1,runner_called=0,
                runner_available=0,runner_ahead=0,runner_changes=0)


def replay(task):
    seed,side,opponent,arm = task
    path = ROOT / f'{seed}-{side}-{opponent}-{arm}.json'
    if path.exists():
        return read(path)
    torch.set_num_threads(1)
    a,b = InProcessAgent(AGENT),InProcessAgent(OPPONENTS[opponent])
    left = side=='left'
    nl,nr = (a.controlled_players,b.controlled_players) if left else (b.controlled_players,a.controlled_players)
    env = _make_engine(nl,nr,seed,'5_vs_5',False,None)
    runner = Runner()
    history = deque(maxlen=LOOKBACK)
    history_owner = current = previous_score = None
    possessions = []
    frames = [0]*len(STAGES)
    changed = passed = 0
    try:
        raw = env.reset()
        a.reset()
        b.reset()
        step = 0
        done = False
        while not done:
            ours,theirs = (raw[:nl],raw[nl:]) if left else (raw[nl:],raw[:nl])
            obs = ours[0]
            score = tuple(obs['score'])
            if obs['game_mode']!=0 or obs['ball_owned_team']==1 or score!=previous_score:
                runner.reset()
                current = None
                history.clear()
            previous_score = score
            actions = a.act(ours)
            slot = next((i for i,o in enumerate(ours) if o['ball_owned_team']==0 and o['active']==o['ball_owned_player']),None)
            if slot is not None:
                passed += int(actions[slot] in (9,10,11))
            if slot is None or obs['game_mode']!=0 or obs['ball'][0]>=SHOOT_X:
                history.clear()
            if slot is not None and obs['game_mode']==0:
                if current is None:
                    current = new_possession(step)
                    possessions.append(current)
                if obs['ball'][0]<SHOOT_X:
                    owner = int(ours[slot]['active'])
                    if owner!=history_owner:
                        history.clear()
                    history_owner = owner
                    pressure,stage,relaxed,gain = geometry(ours[slot])
                    if current['first_eligible']<0:
                        current['first_eligible'] = step
                    if pressure:
                        if current['pressure_step']<0:
                            current.update(pressure_step=step,onset_stage=stage,onset_history=len(history))
                            leads = [step-t for t,open_lane in history if open_lane]
                            if leads:
                                current.update(early_open=True,early_lead=min(leads))
                        frames[stage] += 1
                        current['pressure_frames'] += 1
                        current['best_stage'] = max(current['best_stage'],stage)
                        current['origin_relaxed'] |= relaxed
                        current['max_gain'] = max(current['max_gain'],gain)
                        if stage>=1 and current['first_ahead']<0:
                            current['first_ahead'] = step
                    history.append((step,stage==5 and not pressure))
                    if arm=='support':
                        cmd = runner.command(ours,slot)
                        if pressure:
                            current['runner_called'] += 1
                            if cmd is not None:
                                current['runner_available'] += 1
                                mate = int(ours[cmd[0]]['active'])
                                current['runner_ahead'] += int(obs['left_team'][mate,0]-obs['left_team'][owner,0]>=MIN_GAIN)
                        if cmd is not None:
                            j,action = cmd
                            if j==slot:
                                raise ValueError('Carrier override')
                            changed += int(actions[j]!=action)
                            current['runner_changes'] += int(actions[j]!=action)
                            actions[j] = action
            other = b.act(theirs)
            raw,_,done,_ = env.step(actions+other if left else other+actions)
            step += 1
        post = raw[0 if left else nl]
        gf,ga = map(int,post['score'])
        result = dict(seed=seed,side=side,opponent=opponent,arm=arm,steps=step,gf=gf,ga=ga,
                      changed_off_ball=changed,owned_passes=passed,possessions=len(possessions),
                      pressured=sum(r['pressure_frames']>0 for r in possessions),
                      forward=sum(r['best_stage']==5 for r in possessions),
                      pressure_frames=sum(frames),forward_frames=frames[-1],frames=frames,rows=possessions)
        atomic_write_json(path,result)
        return result
    finally:
        env.close()
        a.close()
        b.close()


def summarize(games):
    archived = {}
    with (PREVIOUS/'games.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            archived[int(r['seed']),r['side'],r['opponent'],r['arm']]=r
    rows, game_rows = [], []
    for g in games:
        key = {k:g[k] for k in ('seed','side','opponent','arm')}
        ref = archived[tuple(key.values())]
        fields = ('gf','ga','steps','changed_off_ball','owned_passes','possessions','pressured',
                  'forward','pressure_frames','forward_frames')
        for k in fields:
            if g[k]!=int(ref[k]):
                raise ValueError(f'Replay differs from archive: {key}, {k}, {g[k]} vs {ref[k]}')
        game_rows.append(dict(**key,**{k:g[k] for k in fields},**dict(zip(STAGES,g['frames']))))
        rows.extend(dict(**key,**r,reason=STAGES[r['best_stage']]) for r in g['rows'] if r['pressure_frames'])
    totals = {}
    for opp,arm in product(OPPONENTS,ARMS):
        group = [r for r in rows if r['opponent']==opp and r['arm']==arm]
        blocked = [r for r in group if r['best_stage']<5]
        totals[f'{opp}-{arm}'] = dict(n=len(group),stages=[sum(r['best_stage']==i for r in group) for i in range(6)],
            onset=[sum(r['onset_stage']==i for r in group) for i in range(6)],
            onset_no_history=sum(r['onset_history']==0 for r in group),
            pre_sample=sum(r['onset_history']>0 for r in blocked),early=sum(r['early_open'] for r in blocked),
            at_origin_only=sum(r['origin_relaxed'] for r in blocked),
            all_behind=sum(r['max_gain']<=0 for r in group),late=sum(r['onset_stage']==0 and r['best_stage']>=1 for r in group),
            runner_available=sum(r['runner_available']>0 for r in group),runner_ahead=sum(r['runner_ahead']>0 for r in group))
    REPORT.mkdir(parents=True,exist_ok=True)
    write_table(REPORT/'possessions.csv',rows)
    write_table(REPORT/'games.csv',game_rows)
    atomic_write_json(REPORT/'summary.json',dict(verified=len(games),stages=list(STAGES),groups=totals))
    atomic_write_json(REPORT/'protocol.json',read(ROOT/'protocol.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    old=read(PREVIOUS/'protocol.json')
    if fingerprint(AGENT.as_posix())!=old['policy'] or any(fingerprint(v)!=old['opponent_hashes'][k] for k,v in OPPONENTS.items()):
        raise ValueError('Archive policy or opponent changed')
    protocol=dict(archive=sha(PREVIOUS/'games.csv'), original_protocol=sha(PREVIOUS/'protocol.json'),
                  implementation=sha(__file__),runner=sha('scripts/test_diagonal_support.py'),lookback=LOOKBACK)
    marker=ROOT/'protocol.json'
    if marker.exists() and read(marker)!=protocol:
        raise ValueError('Cached diagnostic inputs changed')
    atomic_write_json(marker,protocol)
    with ProcessPoolExecutor(args.workers) as pool:
        games=list(pool.map(replay,product(SEEDS,('left','right'),OPPONENTS,ARMS)))
    summarize(games)


if __name__=='__main__':
    main()
