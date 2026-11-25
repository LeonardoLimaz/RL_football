"""Paired 5v5 test of an off-ball run during a contested loose ball."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.file_io import atomic_write_json
from scripts.db5_runtime import sha
from scripts.diagnose_diagonal_lanes import geometry
from scripts.evaluate_population import fingerprint
from scripts.run_opponent_study import read
from scripts.scripted_e10 import MIN_GAIN, SHOOT_X
from scripts.test_diagonal_support import AGENT, OPPONENTS, Runner

ROOT = Path('runs/early-support')
REPORT = Path('reports/apoio-antecipado')
ARMS = ('original','after','early')
SEEDS = list(range(17800000,17800012))
RADIUS = .15


def contender(raw):
    """Protect the player chasing the ball. Both teams must be close enough to contest."""
    obs = raw[0]
    ball = obs['ball'][:2]
    rivals = obs['right_team'][np.asarray(obs['right_team_active'],dtype=bool)]
    if not len(rivals) or np.linalg.norm(rivals-ball,axis=1).min()>RADIUS:
        return None
    candidates = [(float(np.linalg.norm(obs['left_team'][o['active']]-ball)),i)
                  for i,o in enumerate(raw) if obs['left_team_active'][o['active']] and obs['left_team_roles'][o['active']]!=0]
    if candidates:
        distance,slot = min(candidates)
        if distance<=RADIUS:
            return slot
    return None


def play(task):
    seed,side,opponent,arm = task
    path = ROOT/f'{seed}-{side}-{opponent}-{arm}.json'
    if path.exists():
        return read(path)
    torch.set_num_threads(1)
    agent,other_agent = InProcessAgent(AGENT),InProcessAgent(OPPONENTS[opponent])
    left = side=='left'
    nl,nr = (agent.controlled_players,other_agent.controlled_players) if left else (other_agent.controlled_players,agent.controlled_players)
    env = _make_engine(nl,nr,seed,'5_vs_5',False,None)
    support,preview = Runner(),Runner()
    counts = Counter()
    events = []
    last_owner = last_score = chosen = None
    preview_steps = 0
    saw_pressure = saw_lane = False
    try:
        raw = env.reset()
        agent.reset()
        other_agent.reset()
        done = False
        step = 0
        while not done:
            ours,theirs = (raw[:nl],raw[nl:]) if left else (raw[nl:],raw[:nl])
            obs = ours[0]
            score = tuple(obs['score'])
            owner = int(obs['ball_owned_team'])
            playing = obs['game_mode']==0
            if not playing or score!=last_score:
                last_owner = chosen = None
                preview_steps = 0
                preview.reset()
            if not playing or owner==1 or score!=last_score:
                support.reset()
                saw_pressure = saw_lane = False
            last_score = score
            baseline = agent.act(ours)
            actions = list(baseline)
            carrier = next((i for i,o in enumerate(ours) if owner==0 and o['active']==o['ball_owned_player']),None)
            if playing and owner==-1 and last_owner==1 and obs['ball'][0]<SHOOT_X:
                chase = contender(ours)
                if chase is not None:
                    command = preview.command(ours,chase)
                    if command is not None:
                        j,action = command
                        if j==chase:
                            raise ValueError('Runner replaced the ball chaser')
                        chosen = int(ours[j]['active'])
                        preview_steps += 1
                        counts['eligible_frames'] += 1
                        if arm=='early':
                            counts['early_changes'] += int(actions[j]!=action)
                            actions[j] = action
            if playing and owner in (0,1):
                if preview_steps:
                    counts['contests'] += 1
                    counts['contest_wins'] += int(owner==0)
                if last_owner==1 and owner==0 and carrier is not None and obs['ball'][0]<SHOOT_X:
                    o = ours[carrier]
                    pressure,stage,_,gain = geometry(o)
                    counts['recoveries'] += 1
                    counts['ahead'] += int(stage>=1)
                    counts['free_lane'] += int(stage==5)
                    counts['pressured_at_recovery'] += int(pressure)
                    if chosen is not None:
                        counts['designated_recoveries'] += 1
                        runner_ahead = bool(o['left_team_active'][chosen] and chosen!=o['active'] and
                            o['left_team'][chosen,0]-o['left_team'][o['active'],0]>=MIN_GAIN)
                        counts['designated_ahead'] += int(runner_ahead)
                    else:
                        runner_ahead = None
                    events.append(dict(step=step,pressure=pressure,stage=stage,max_gain=gain,
                        eligible_frames=preview_steps,runner=chosen,runner_ahead=runner_ahead))
                chosen = None
                preview_steps = 0
                preview.reset()
                last_owner = owner
            if carrier is not None and playing:
                if obs['ball'][0]<SHOOT_X:
                    pressure,stage,_,_ = geometry(ours[carrier])
                    if pressure and not saw_pressure:
                        counts['pressured_possessions'] += 1
                        saw_pressure = True
                    if pressure and stage==5 and not saw_lane:
                        counts['lane_possessions'] += 1
                        saw_lane = True
                    if arm!='original':
                        choice = support.command(ours,carrier)
                        if choice is not None:
                            i,action = choice
                            if i==carrier:
                                raise ValueError('Possession support replaced the carrier')
                            actions[i] = action
            if carrier is not None:
                if actions[carrier]!=baseline[carrier]:
                    raise ValueError('Carrier action changed')
                counts['pass_requests'] += int(actions[carrier] in (9,10,11))
            other = other_agent.act(theirs)
            raw,_,done,_ = env.step(actions+other if left else other+actions)
            step += 1
        post = raw[0 if left else nl]
        gf,ga = map(int,post['score'])
        row = dict(seed=seed,side=side,opponent=opponent,arm=arm,steps=step,gf=gf,ga=ga,
                   score=float(gf>ga)+.5*(gf==ga),counts=counts,events=events)
        atomic_write_json(path,row)
        return row
    finally:
        env.close()
        agent.close()
        other_agent.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=8)
    args = p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    protocol = dict(seeds=SEEDS,sides=['left','right'],arms=list(ARMS),opponents=OPPONENTS,
        radius=RADIUS,primary='early vs after: teammate ahead at confirmed recovery and all goals conceded per match',
        policy=fingerprint(AGENT.as_posix()),opponent_hashes={k:fingerprint(v) for k,v in OPPONENTS.items()},
        code={f:sha(f) for f in ('scripts/study_early_support.py','scripts/test_diagonal_support.py',
             'scripts/diagnose_diagonal_lanes.py','scripts/scripted_e10.py')},gfootball=version('gfootball'))
    marker = ROOT/'protocol.json'
    if marker.exists() and read(marker)!=protocol:
        raise ValueError('Inputs changed since the cached games')
    atomic_write_json(marker,protocol)
    with ProcessPoolExecutor(args.workers) as pool:
        games=list(pool.map(play,product(SEEDS,protocol['sides'],OPPONENTS,ARMS)))
    from scripts.analyze_early_support import summarize
    summarize(games)


if __name__=='__main__':
    main()
