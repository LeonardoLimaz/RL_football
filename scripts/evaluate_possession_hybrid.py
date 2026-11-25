"""Paired full matches of the possession hybrid, each source and the tournament candidate."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.file_io import atomic_write_json
from core.football_events_team import FootballEventTrackerTeam
from scripts.analyze_cover_shots import entry_map
from scripts.build_possession_hybrid import ROOT, HYBRID, AGENTS, OPPONENTS
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.run_opponent_study import read


def contacts(tracker, before, actions, after, step, done):
    events = tracker.transition(before[0],actions[0],after[0],step,done,
                                extra_requests=zip(before[1:],actions[1:]))
    return [e['kick_step'] for e in events if e['kind']=='kick_candidate'
            and e['kick_kind']=='shot' and not e['ambiguous']]


def transitions(owners, modes, scores):
    """Confirmed own-to-opponent transfers, allowing loose ball frames."""
    last_owner = -1
    last_loss = None
    losses = quick_goals = 0
    for t,owner in enumerate(owners):
        if t and modes[t] and modes[t]!=modes[t-1]:
            last_owner,last_loss = -1,None
        if owner==1 and last_owner==0:
            losses += 1
            last_loss = t
        if owner==0:
            last_loss = None
        if owner!=-1:
            last_owner = owner
        if scores[t+1,1]>scores[t,1] and last_loss is not None and t+1-last_loss<=50:
            quick_goals += 1
        if np.any(scores[t+1]!=scores[t]):
            last_owner,last_loss = -1,None
    return losses,quick_goals


def match(task):
    arm,opp,seed,side=task
    dest=ROOT/'matches'/arm/opp/f'{seed}-{side}.json'
    if dest.exists():
        row=read(dest)
        if (row['arm'],row['opponent'],row['seed'],row['side'])!=task:
            raise ValueError(f'Unexpected cached match: {dest}')
        return row
    torch.set_num_threads(1)
    a=InProcessAgent(AGENTS[arm])
    b=InProcessAgent(OPPONENTS[opp]) if opp!='builtin' else None
    left=side=='left'
    na,nb=a.controlled_players,b.controlled_players if b else 0
    nl,nr=(na,nb) if left else (nb,na)
    env=_make_engine(nl,nr,seed,'5_vs_5',False,None)
    own_tracker,opp_tracker=FootballEventTrackerTeam(),FootballEventTrackerTeam()
    frames,own_shots,opp_shots=[],[],[]
    try:
        obs=env.reset()
        a.reset()
        if b: b.reset()
        done=False
        while not done:
            ours,theirs=(obs[:nl],obs[nl:]) if left else (obs[nl:],obs[:nl])
            actions=a.act(ours)
            other=b.act(theirs) if b else []
            t=len(frames)
            first=ours[0]
            frames.append((int(first['ball_owned_team']),first['ball'].copy(),int(first['game_mode']),first['score'].copy()))
            after,_,done,_=env.step(actions+other if left else other+actions)
            next_a,next_b=(after[:nl],after[nl:]) if left else (after[nl:],after[:nl])
            own_shots.extend(contacts(own_tracker,ours,actions,next_a,t,done))
            if b:
                opp_shots.extend(contacts(opp_tracker,theirs,other,next_b,t,done))
            obs=after
        gf,ga=map(int,next_a[0]['score'])
    finally:
        env.close()
        a.close()
        if b: b.close()
    d={k:np.asarray(v) for k,v in zip(('ball_owned_team','ball','game_mode','score'),zip(*frames))}
    trace=entry_map(d)
    losses,quick=transitions(d['ball_owned_team'],d['game_mode'],np.vstack((d['score'],[gf,ga])))
    row=dict(arm=arm,opponent=opp,seed=seed,side=side,games=1,wins=int(gf>ga),draws=int(gf==ga),
             losses=int(gf<ga),goals_for=gf,goals_against=ga,entries=len(set(trace[trace>=0])),
             own_shots=len(own_shots),lost_possessions=losses,quick_concessions=quick)
    if b:
        row.update(shots_against=len(opp_shots),entries_with_shot=len({trace[t] for t in opp_shots if trace[t]>=0}))
    dest.parent.mkdir(parents=True,exist_ok=True)
    atomic_write_json(dest,row)
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if read(HYBRID/'check_full.json')['verdict']!='PASS':
        raise ValueError('Hybrid submission failed arena.check')
    hashes={p.as_posix():fingerprint(p.as_posix()) for p in AGENTS.values()}
    if hashes[HYBRID.as_posix()]!=read(ROOT/'routing.json')['hybrid_hash']:
        raise ValueError('Hybrid differs from its verified export')
    seeds=list(range(17300000,17300012))
    schedule=dict(seeds=seeds,sides=['left','right'],candidates={k:p.as_posix() for k,p in AGENTS.items()},
        opponents=OPPONENTS,hashes={**hashes,**{s:fingerprint(s) for s in OPPONENTS.values()}},
        code=sha(__file__),gfootball=version('gfootball'),score='(wins + 0.5 * draws) / games')
    path=ROOT/'matches/schedule.json'
    path.parent.mkdir(exist_ok=True)
    if path.exists() and read(path)!=schedule:
        raise ValueError('Evaluation inputs changed')
    atomic_write_json(path,schedule)
    tasks=[(arm,opp,s,side) for s in seeds for opp in OPPONENTS for side in schedule['sides'] for arm in AGENTS]
    totals={opp:{arm:Counter() for arm in AGENTS} for opp in OPPONENTS}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(match,t) for t in tasks]
        for i,job in enumerate(as_completed(jobs),1):
            row=job.result()
            totals[row['opponent']][row['arm']].update({k:v for k,v in row.items() if k not in ('arm','opponent','seed','side')})
            if i%24==0:
                print(f'{i}/{len(tasks)} jogos',flush=True)
    for by_arm in totals.values():
        for r in by_arm.values():
            r['score']=(r['wins']+.5*r['draws'])/r['games']
    atomic_write_json(ROOT/'comparison.json',totals)


if __name__=='__main__':
    main()
