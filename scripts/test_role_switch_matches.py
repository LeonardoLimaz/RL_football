"""Play paired, unassisted full matches; count deep opponent possessions leading to shots."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.file_io import atomic_write_json
from core.football_events_team import FootballEventTrackerTeam
from scripts.analyze_cover_shots import entry_map
from scripts.collect_role_switch import BASE,ROOT,TEMPLATE
from scripts.evaluate_population import fingerprint
from scripts.db5_runtime import sha


AGENTS={'frozen':BASE, **{arm:(ROOT/arm/'submission').as_posix() for arm in ('old','new')}}
OPPONENTS={'template':TEMPLATE,'v2':'runs/opponent-study/scripted-v2'}
OUT=ROOT/'matches'


def match(task):
    arm,opp,seed,side=task
    dest=OUT/arm/opp/f'{seed}-{side}.json'
    if dest.is_file():
        row=json.loads(dest.read_text())
        if (row['arm'],row['opponent'],row['seed'],row['side'])!=task:
            raise ValueError(f'Wrong saved match: {dest}')
        return row
    torch.set_num_threads(1)
    a,b=InProcessAgent(AGENTS[arm]),InProcessAgent(OPPONENTS[opp])
    left=side=='left'
    nl,nr=(a.controlled_players,b.controlled_players) if left else (b.controlled_players,a.controlled_players)
    env=_make_engine(nl,nr,seed,'5_vs_5',False,None)
    shots,frames=[],[]
    tracker=FootballEventTrackerTeam()
    try:
        obs=env.reset()
        a.reset()
        b.reset()
        done=False
        while not done:
            ours,theirs=(obs[:nl],obs[nl:]) if left else (obs[nl:],obs[:nl])
            first=ours[0]
            frames.append((int(first['ball_owned_team']),first['ball'].copy(),int(first['game_mode']),first['score'].copy()))
            actions,opp_actions=a.act(ours),b.act(theirs)
            after,_,done,_=env.step(actions+opp_actions if left else opp_actions+actions)
            events=tracker.transition(theirs[0],opp_actions[0],after[nl] if left else after[0],
                       len(frames)-1,done,extra_requests=zip(theirs[1:],opp_actions[1:]))
            shots.extend(e['kick_step'] for e in events if e['kind']=='kick_candidate' and e['kick_kind']=='shot' and not e['ambiguous'])
            obs=after
        gf,ga=map(int,(obs[0] if left else obs[nl])['score'])
    finally:
        env.close()
        a.close()
        b.close()
    trace=entry_map({k:np.asarray(v) for k,v in zip(('ball_owned_team','ball','game_mode','score'),zip(*frames))})
    entries={int(t) for t in trace if t>=0}
    shot_entries={int(trace[t]) for t in shots if trace[t]>=0}
    row=dict(arm=arm,opponent=opp,seed=seed,side=side,games=1,entries=len(entries),entries_with_shot=len(shot_entries),
             shots=len(shots),goals_for=gf,goals_against=ga,wins=int(gf>ga),draws=int(gf==ga),losses=int(gf<ga))
    dest.parent.mkdir(parents=True,exist_ok=True)
    atomic_write_json(dest,row)
    return row


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    seeds=list(range(17100000,17100012))
    plan=dict(seeds=seeds,sides=['left','right'],arms=AGENTS,opponents=OPPONENTS,
        hashes={p:fingerprint(p) for p in (*AGENTS.values(),*OPPONENTS.values())},
        code=sha(__file__), detector=sha('core/football_events_team.py'))
    p=OUT/'schedule.json'
    if p.exists() and json.loads(p.read_text())!=plan:
        raise ValueError('Test schedule changed')
    atomic_write_json(p,plan)
    tasks=[(arm,opp,seed,side) for seed in seeds for opp in OPPONENTS for side in plan['sides'] for arm in AGENTS]
    totals={opp:{arm:Counter() for arm in AGENTS} for opp in OPPONENTS}
    with ProcessPoolExecutor(7) as pool:
        for i,row in enumerate(pool.map(match,tasks),1):
            totals[row['opponent']][row['arm']].update({k:v for k,v in row.items() if k not in ('arm','opponent','seed','side')})
            if i%12==0: print(f'{i}/{len(tasks)} jogos',flush=True)
    atomic_write_json(ROOT/'comparison.json',totals)
    print(json.dumps(totals,indent=2))


if __name__=='__main__':
    main()
