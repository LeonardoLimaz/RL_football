"""Held-out template games with one situational passing attempt per possession."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import shutil

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.db5_encoder import encode_raw
from core.file_io import atomic_write_json
from core.football_events_team import FootballEventTrackerTeam
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.investigate_pressure_pass import AGENT, OPP, REPORT, VARIANTS, SHOOT_X, SHORT_PASS_RANGE, WINDOW, lane, direction
from scripts.run_opponent_study import read
from scripts.summarize_pressure_pass import write_table

ROOT = Path('runs/pressure-pass-heldout')
SEEDS = list(range(17600000,17600012))


@torch.inference_mode()
def play(task):
    seed, side, variant = task
    path = ROOT / f'{seed}-{side}-{variant}.json'
    if path.exists():
        return read(path)
    torch.set_num_threads(1)
    policy = torch.jit.load(str(AGENT/'policy.pt')).eval()
    learner, opponent = InProcessAgent(AGENT), InProcessAgent(OPP)
    left = side=='left'
    nl,nr = ((learner.controlled_players,opponent.controlled_players) if left else
             (opponent.controlled_players,learner.controlled_players))
    env = _make_engine(nl,nr,seed,'5_vs_5',False,None)
    def split(raw):
        return (raw[:nl],raw[nl:]) if left else (raw[nl:],raw[:nl])
    tracker = FootballEventTrackerTeam()
    counts = dict(opportunities=0,requests=0,completed=0,progressive=0)
    pending = None
    used = False
    try:
        raw = env.reset()
        opponent.reset()
        prev_score = tuple(split(raw)[0][0]['score'])
        done = False
        step = 0
        while not done:
            ours,theirs = split(raw)
            obs = ours[0]
            score = tuple(obs['score'])
            if obs['game_mode']!=0 or obs['ball_owned_team']==1 or score != prev_score:
                used,pending = False,None
            prev_score = score
            features = torch.from_numpy(encode_raw(ours))
            actions = policy(features).argmax(-1).tolist()
            slot = next((j for j,o in enumerate(ours) if o['ball_owned_team']==0 and o['ball_owned_player']==o['active']),None)
            if pending is not None:
                player, action = pending
                if slot is not None and ours[slot]['active']==player and features[slot,action]>.5:
                    actions[slot] = action
                pending = None
            elif (not used and slot is not None and obs['game_mode']==0 and obs['ball'][0]<SHOOT_X
                  and obs['steps_left']>=WINDOW):
                carrier = ours[slot]
                _,target,_ = lane(carrier)
                if target is not None:
                    player = int(carrier['active'])
                    delta = obs['left_team'][target] - obs['left_team'][player]
                    action = 11 if np.linalg.norm(delta)<=SHORT_PASS_RANGE else 9
                    if features[slot,action]>.5:
                        used = True
                        counts['opportunities'] += 1
                        if variant=='aimed':
                            actions[slot] = direction(delta)
                            pending = player,action
                        elif variant=='direct':
                            actions[slot] = action
            if slot is not None:
                counts['requests'] += int(actions[slot] in (9,10,11))
            other = opponent.act(theirs)
            after,_,done,_ = env.step(actions+other if left else other+actions)
            post = split(after)[0][0]
            events = tracker.transition(obs,actions[0],post,step,done,extra_requests=zip(ours[1:],actions[1:]))
            for event in events:
                if event['kind']=='pass_completed' and not event['ambiguous']:
                    counts['completed'] += 1
                    counts['progressive'] += int(float(post['ball'][0])-event['origin'][0]>=.10)
            raw = after
            step += 1
        gf,ga = map(int,post['score'])
        row = dict(seed=seed,side=side,variant=variant,steps=step,gf=gf,ga=ga,
                   points=float(gf>ga)+.5*(gf==ga),**counts)
        atomic_write_json(path,row)
        return row
    finally:
        env.close()
        learner.close()
        opponent.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    plan = dict(seeds=SEEDS,sides=['left','right'],variants=VARIANTS,opponent=fingerprint(OPP),
                policy=fingerprint(AGENT.as_posix()),implementation=sha(__file__),
                geometry=sha('scripts/investigate_pressure_pass.py'))
    import json
    plan = json.loads(json.dumps(plan))
    marker = ROOT/'schedule.json'
    if marker.exists() and plan!=read(marker):
        raise ValueError('Previous held-out games used different inputs')
    atomic_write_json(marker,plan)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(play,product(SEEDS,plan['sides'],VARIANTS)))
    REPORT.mkdir(parents=True,exist_ok=True)
    write_table(REPORT/'heldout_games.csv',rows)
    shutil.copyfile(marker,REPORT/'heldout_schedule.json')
    scores,totals = {},{}
    for v in VARIANTS:
        group = [r for r in rows if r['variant']==v]
        scores[v] = np.array([np.mean([r['points'] for r in group if r['seed']==s]) for s in SEEDS])
        totals[v] = {m:sum(r[m] for r in group) for m in ('gf','ga','opportunities','requests','completed','progressive')}
        totals[v].update(score=scores[v].mean(),wins=sum(r['points']==1 for r in group),
                         draws=sum(r['points']==.5 for r in group),losses=sum(r['points']==0 for r in group))
    indices=np.random.default_rng(176).integers(len(SEEDS),size=(20000,len(SEEDS)))
    for v in VARIANTS[1:]:
        diff=scores[v]-scores['original']
        totals[v].update(delta=diff.mean(),ci95=np.quantile(diff[indices].mean(1),[.025,.975]).tolist())
    atomic_write_json(REPORT/'heldout_summary.json',totals)


if __name__=='__main__':
    main()
