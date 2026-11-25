"""Paired 5v5 test of the actor fine-tuned to preserve decisions with possession."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.db5_encoder import encode_raw
from core.file_io import atomic_write_json
from core.football_events_team import FootballEventTrackerTeam
from scripts.analyze_cover_shots import entry_map
from scripts.collect_role_switch import ROOT as PREVIOUS
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.test_role_switch_matches import OPPONENTS
from scripts.train_role_switch import load_split


ROOT = Path('runs/possession-study/seed167')
AGENTS = {'old': (PREVIOUS/'old/submission').as_posix(),
          'switch': (PREVIOUS/'new/submission').as_posix(),
          'adjusted': (ROOT/'new/submission').as_posix()}


def audit():
    plan = json.loads((PREVIOUS/'data/plan.json').read_text())
    val = load_split(plan['validation'],plan['sides'],'cpu')
    owned = val['anchors'][:,36] > .5
    changed = val['old'] != val['new']
    obs = val['anchors'][owned]
    results = {}
    with torch.inference_mode():
        teacher = torch.jit.load(str(Path(AGENTS['old'])/'policy.pt')).eval()
        targets = teacher(obs).argmax(-1)
        for arm,path in AGENTS.items():
            agent = torch.jit.load(str(Path(path)/'policy.pt')).eval()
            prediction = agent(obs).argmax(-1)
            results[arm] = dict(possession_agreement=int((prediction==targets).sum()),
                                role_switch_agreement=int((agent(val['x'][changed]).argmax(-1)==val['new'][changed]).sum()))
    atomic_write_json(ROOT/'audit.json',dict(own_possession_rows=len(obs),role_disagreements=int(changed.sum()),
                                            results=results))


def match(task):
    arm, opponent, seed, side = task
    dest = ROOT/'matches'/arm/opponent/f'{seed}-{side}.json'
    if dest.exists():
        row = json.loads(dest.read_text())
        if (row['arm'],row['opponent'],row['seed'],row['side']) != task:
            raise ValueError(f'Cached match does not match schedule: {dest}')
        return row
    torch.set_num_threads(1)
    a,b = InProcessAgent(AGENTS[arm]),InProcessAgent(OPPONENTS[opponent])
    left = side=='left'
    nl,nr = (a.controlled_players,b.controlled_players) if left else (b.controlled_players,a.controlled_players)
    env = _make_engine(nl,nr,seed,'5_vs_5',False,None)
    trackers = [FootballEventTrackerTeam(),FootballEventTrackerTeam()]
    shots = [[],[]]
    frames = []
    try:
        obs=env.reset()
        a.reset()
        b.reset()
        done=False
        while not done:
            ours,theirs=(obs[:nl],obs[nl:]) if left else (obs[nl:],obs[:nl])
            first=ours[0]
            step=len(frames)
            if step%64==0:
                if not np.all(encode_raw(ours)[:,36] == (first['ball_owned_team']==0)):
                    raise ValueError('Encoded team-possession flag differs from raw observation')
            frames.append((int(first['ball_owned_team']),first['ball'].copy(),int(first['game_mode']),first['score'].copy()))
            actions,opp_actions=a.act(ours),b.act(theirs)
            after,_,done,_=env.step(actions+opp_actions if left else opp_actions+actions)
            after_ours,after_theirs=(after[:nl],after[nl:]) if left else (after[nl:],after[:nl])
            for j,(raw,acts,next_raw) in enumerate(((ours,actions,after_ours),(theirs,opp_actions,after_theirs))):
                events=trackers[j].transition(raw[0],acts[0],next_raw[0],step,done,extra_requests=zip(raw[1:],acts[1:]))
                shots[j].extend(e['kick_step'] for e in events if e['kind']=='kick_candidate' and
                                e['kick_kind']=='shot' and not e['ambiguous'])
            obs=after
        gf,ga=map(int,(obs[0] if left else obs[nl])['score'])
    finally:
        env.close()
        a.close()
        b.close()
    trace=entry_map({k:np.asarray(v) for k,v in zip(('ball_owned_team','ball','game_mode','score'),zip(*frames))})
    entries=set(trace[trace>=0])
    shot_entries={int(trace[t]) for t in shots[1] if trace[t]>=0}
    row=dict(arm=arm,opponent=opponent,seed=seed,side=side,games=1,entries=len(entries),
             entries_with_shot=len(shot_entries),own_shots=len(shots[0]),shots_against=len(shots[1]),
             goals_for=gf,goals_against=ga,wins=int(gf>ga),draws=int(gf==ga),losses=int(gf<ga))
    dest.parent.mkdir(parents=True,exist_ok=True)
    atomic_write_json(dest,row)
    return row


def main():
    torch.set_num_threads(1)
    if json.loads((ROOT/'new/submission/check_full.json').read_text())['verdict'] != 'PASS':
        raise ValueError('Adjusted export failed the official verifier')
    audit()
    seeds=list(range(17200000,17200012))
    schedule=dict(seeds=seeds,sides=['left','right'],arms=AGENTS,opponents=OPPONENTS,
                  hashes={s:fingerprint(s) for s in (*AGENTS.values(),*OPPONENTS.values())},
                  evaluation=sha(__file__), detector=sha('core/football_events_team.py'),
                  criteria='Versus switch: more goals for, no increase in entries with shot or goals against, per opponent.')
    plan=ROOT/'matches/schedule.json'
    plan.parent.mkdir(exist_ok=True)
    if plan.exists() and json.loads(plan.read_text())!=schedule:
        raise ValueError('Evaluation inputs changed')
    atomic_write_json(plan,schedule)
    tasks=[(arm,opp,seed,side) for seed in seeds for opp in OPPONENTS for side in schedule['sides'] for arm in AGENTS]
    totals={opp:{arm:Counter() for arm in AGENTS} for opp in OPPONENTS}
    with ProcessPoolExecutor(7) as pool:
        jobs=[pool.submit(match,t) for t in tasks]
        for i,job in enumerate(as_completed(jobs),1):
            row=job.result()
            totals[row['opponent']][row['arm']].update({k:v for k,v in row.items() if k not in ('arm','opponent','seed','side')})
            if i%12==0:
                print(f'{i}/{len(tasks)} jogos concluídos',flush=True)
    atomic_write_json(ROOT/'comparison.json',totals)


if __name__=='__main__':
    main()
