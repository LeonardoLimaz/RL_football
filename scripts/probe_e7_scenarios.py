"""Check that E7 geometry is seeded and approach can outperform immediate shots."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json
from scripts.validate_event_counterfactuals import register_fixtures
from scripts.collect_event_validation import direction
from envs.custom_envs.gfootball import GFootballEnv


def main():
    register_fixtures(); results=[]
    for scenario in ('e7_near','e7_mid','e7_far'):
        env=GFootballEnv(scenario,features='enhanced139',rewards='scoring')
        try:
            for seed in range(701,711):
                for mode in ('immediate','approach'):
                    env.reset(seed=seed); initial=env.raw_observations()[0]
                    start=list(map(float,initial['ball']))
                    keeper=list(map(float,initial['right_team'][0]))
                    assert keeper[0]>.9,keeper
                    score=0.; steps=0
                    while True:
                        raw=env.raw_observations()[0]
                        if mode=='immediate': action=12
                        else:
                            pos=np.asarray(raw['left_team'][raw['active']]); ball=np.asarray(raw['ball'][:2])
                            owned=raw['ball_owned_team']==0 and raw['ball_owned_player']==raw['active']
                            action=12 if owned and ball[0]>.8 and abs(ball[1])<.12 else direction((np.array([.85,0.]) if owned else ball)-pos)
                        _,reward,term,trunc,_=env.step(action); score+=float(reward); steps+=1
                        if term or trunc: break
                        assert steps<402
                    results.append(dict(scenario=scenario,seed=seed,mode=mode,start=start,keeper=keeper,score=score,steps=steps))
            env.reset(seed=701); a=env.raw_observations()[0]['ball'].copy()
            env.reset(seed=701); assert np.array_equal(a,env.raw_observations()[0]['ball'])
        finally: env.close()
    summary=[]
    for scenario in ('e7_near','e7_mid','e7_far'):
        for mode in ('immediate','approach'):
            selected=[r for r in results if r['scenario']==scenario and r['mode']==mode]
            summary.append(dict(scenario=scenario,mode=mode,goals=sum(r['score']>0 for r in selected),episodes=len(selected)))
    out=Path('results/e7_preflight'); out.mkdir(exist_ok=True)
    atomic_write_json(out/'scenarios.json',dict(results=results,summary=summary,note='Scripted feasibility probe, not trained-agent performance; seeds excluded from evaluation.'))
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
