"""Unseen full-match fixtures for the exported selector and the identical parent actor."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
import shutil

import numpy as np
import torch
from arena.agents import BuiltinAI,InProcessAgent
from arena.match import _make_engine
from core.file_io import atomic_write_json
from core.football_events_team import FootballEventTrackerTeam
from scripts.collect_pass_selector import ROOT,REPORT,SUB,AGENT,OPP,SIDES
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.run_opponent_study import ORIGINAL,read
from scripts.summarize_pressure_pass import write_table

SEEDS=list(range(18200000,18200012))
OPPONENTS={'builtin':'builtin',**OPP,'mappo':ORIGINAL.as_posix()}
CANDIDATES={'original':AGENT,'selector':SUB}
COUNTERS=('possessions','progressed','losses','passes','completed','progressive_passes')


def game(task):
    seed,side,opp,arm=task
    path=ROOT/'matches'/arm/f'{seed}-{side}-{opp}.json'
    if path.exists():
        return
    torch.set_num_threads(1)
    a=InProcessAgent(CANDIDATES[arm])
    b=BuiltinAI() if opp=='builtin' else InProcessAgent(OPPONENTS[opp])
    left=side=='left'
    nl,nr=(a.controlled_players,b.controlled_players) if left else (b.controlled_players,a.controlled_players)
    env=_make_engine(nl,nr,seed,'5_vs_5',False,None)
    tracker=FootballEventTrackerTeam()
    def partition(raw):
        return (raw[:nl],raw[nl:]) if left else (raw[nl:],raw[:nl])
    counts=Counter()
    origin=last_score=None
    progressed=False
    try:
        raw=env.reset()
        a.reset()
        b.reset()
        step=0
        done=False
        while not done:
            ours,theirs=partition(raw)
            o=ours[0]
            score=tuple(o['score'])
            if o['game_mode'] or score!=last_score:
                origin=None
            if o['game_mode']==0:
                if o['ball_owned_team']==1 and origin is not None:
                    counts['losses']+=1
                    origin=None
                elif o['ball_owned_team']==0:
                    if origin is None:
                        origin=float(o['ball'][0])
                        counts['possessions']+=1
                        progressed=False
                    elif not progressed and o['ball'][0]>=origin+.10:
                        counts['progressed']+=1
                        progressed=True
            last_score=score
            actions=a.act(ours)
            other=b.act(theirs)
            counts['passes']+=sum(act in (9,10,11) and ob['ball_owned_team']==0 and ob['ball_owned_player']==ob['active']
                                  for ob,act in zip(ours,actions))
            raw,_,done,_=env.step(actions+other if left else other+actions)
            post=partition(raw)[0][0]
            for e in tracker.transition(o,actions[0],post,step,done,extra_requests=zip(ours[1:],actions[1:])):
                if e['kind']=='pass_completed' and not e.get('ambiguous',False):
                    counts['completed']+=1
                    counts['progressive_passes']+=int(post['ball'][0]-e['origin'][0]>=.10)
            step+=1
        gf,ga=map(int,post['score'])
        row=dict(seed=seed,side=side,opponent=opp,arm=arm,games=1,steps=step,gf=gf,ga=ga,
                 points=float(gf>ga)+.5*(gf==ga),**{k:counts[k] for k in COUNTERS})
        atomic_write_json(path,row)
    finally:
        env.close()
        a.close()
        b.close()


def summarize():
    rows=[]
    for arm,s,side,opp in product(CANDIDATES,SEEDS,SIDES,OPPONENTS):
        r=read(ROOT/'matches'/arm/f'{s}-{side}-{opp}.json')
        if (r['arm'],r['seed'],r['side'],r['opponent'],r['steps'])!=(arm,s,side,opp,3001):
            raise ValueError('Invalid game')
        rows.append(r)
    idx=np.random.default_rng(182).integers(len(SEEDS),size=(20000,len(SEEDS)))
    metrics={'score':('points','games'),'goals_for':('gf','games'),'goals_against':('ga','games'),
             'progression':('progressed','possessions'),'loss_rate':('losses','possessions')}
    totals,paired={},{}
    for opp in (*OPPONENTS,'panel'):
        totals[opp],paired[opp]={},{}
        bootstrap={}
        for arm in CANDIDATES:
            group=[r for r in rows if r['arm']==arm and (opp=='panel' or r['opponent']==opp)]
            sums={k:sum(r[k] for r in group) for k in ('gf','ga','games','points',*COUNTERS)}
            sums.update(wins=sum(r['points']==1 for r in group),draws=sum(r['points']==.5 for r in group),
                        defeats=sum(r['points']==0 for r in group))
            bootstrap[arm]={}
            for m,(n,d) in metrics.items():
                a=np.array([[sum(r[k] for r in group if r['seed']==s) for k in (n,d)] for s in SEEDS])
                sample=a[idx].sum(1)
                sums[m]=sums[n]/sums[d]
                bootstrap[arm][m]=sample[:,0]/sample[:,1]
            totals[opp][arm]=sums
        for m in metrics:
            delta=totals[opp]['selector'][m]-totals[opp]['original'][m]
            ci=np.quantile(bootstrap['selector'][m]-bootstrap['original'][m],[.025,.975])
            paired[opp][m]=dict(delta=delta,ci95=ci.tolist())
    write_table(REPORT/'games.csv',rows)
    atomic_write_json(REPORT/'match_results.json',dict(totals=totals,paired=paired))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=(*CANDIDATES,'both'),default='both')
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    arms=list(CANDIDATES) if args.arm=='both' else [args.arm]
    REPORT.mkdir(parents=True,exist_ok=True)
    for arm in arms:
        path=ROOT/'matches'/arm
        path.mkdir(parents=True,exist_ok=True)
        marker=path/'schedule.json'
        if arm=='selector' and read(SUB/'check_full.json')['verdict']!='PASS':
            raise ValueError('Selector has not passed official check')
        plan=dict(seeds=SEEDS,sides=list(SIDES),opponents={k:fingerprint(v) for k,v in OPPONENTS.items()},
                  arm=arm,candidate=fingerprint(CANDIDATES[arm].as_posix()),code=sha(__file__),gfootball=version('gfootball'))
        if marker.exists() and read(marker)!=plan:
            raise ValueError('Full-match inputs changed')
        atomic_write_json(marker,plan)
        shutil.copyfile(marker,REPORT/f'schedule_{arm}.json')
    tasks=list(product(SEEDS,SIDES,OPPONENTS,arms))
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(game,tasks),1):
            if i%16==0:
                print(f'{i}/{len(tasks)}',flush=True)
    if all(len(list((ROOT/'matches'/a).glob('182*.json')))==len(SEEDS)*len(SIDES)*len(OPPONENTS) for a in CANDIDATES):
        summarize()


if __name__=='__main__':
    main()
