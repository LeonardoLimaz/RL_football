"""D7 limited causal checks: suppress first eligible pass group in each sampled game."""
import json
from pathlib import Path
import numpy as np
from core.file_io import atomic_write_json


def replay(meta, actions, recorded, selected, suppress):
    from arena.match import _make_engine
    left = meta['side'] == 'left'
    env = _make_engine(4 if left else 0, 0 if left else 4, meta['seed'], '5_vs_5', False, None)
    start = selected['step']; end = min(start+24, len(actions)-1)
    rows = {r['step']:r for r in recorded}
    output=[]; slot=None; first=None; last=None; max_error=0.
    try:
        raw=env.reset()
        for t in range(end+1):
            if t in rows and not suppress:
                row=rows[t]; observation=next(o for o in raw if o['active']==row['active'])
                error=float(np.abs(np.array(observation['ball'])-row['ball']).max())
                max_error=max(max_error,error)
                assert error < 1e-6, (meta['id'],t,error)
                assert observation['ball_owned_team']==0 and observation['ball_owned_player']==row['active']
            if t==0:
                slot=next(i for i,o in enumerate(raw) if o['active']==selected['active'])
                first=start
                while first>0 and actions[first-1,slot]==selected['action']: first-=1
                last=start
                while last+1<len(actions) and actions[last+1,slot]==selected['action']: last+=1
                assert start-first<=12, 'Long ambiguous command group'
            applied=actions[t].copy()
            if suppress and first<=t<=last: applied[slot]=0
            raw,_,done,_=env.step(applied.tolist())
            if t>=start:
                o=raw[0]
                output.append(dict(step=t,ball=np.asarray(o['ball']).tolist(),
                    team=int(o['ball_owned_team']),player=int(o['ball_owned_player'])))
            if done: break
        return dict(states=output, first=first, last=last, max_baseline_ball_error=max_error)
    finally: env.close()


def main():
    root=Path('results/d7_db5_attack'); results=[]
    for file in sorted(root.glob('sample_*_owned.jsonl')):
        identity=file.name.removesuffix('_owned.jsonl')
        meta=json.loads((root/(identity+'.json')).read_text())
        rows=[json.loads(l) for l in file.read_text().splitlines()]
        choices=[r for r in rows if r['step']>100 and r['action'] in (9,10,11) and r['distance']<=.03]
        if not choices: continue
        selected=choices[0]; actions=np.load(root/(identity+'_actions.npy'))
        baseline=replay(meta,actions,rows,selected,False)
        altered=replay(meta,actions,rows,selected,True)
        differences=[float(np.linalg.norm(np.array(a['ball'])-b['ball'])) for a,b in zip(baseline['states'],altered['states'])]
        reception=next((r for r in baseline['states'] if r['team']!=-1 and not(r['team']==0 and r['player']==selected['active'])),None)
        result=dict(id=identity,request=selected,baseline=baseline,suppressed=altered,
            ball_effect_within_12=max(differences[:12],default=0)>1e-4,
            max_ball_difference_12=max(differences[:12],default=0),first_other_owner=reception,
            interpretation='Local causal influence of a command group, not general contact precision or useful-pass credit')
        results.append(result); print(identity,result['ball_effect_within_12'],flush=True)
    atomic_write_json(root/'pass_interventions.json',dict(tested=len(results),
        supported=sum(r['ball_effect_within_12'] for r in results),cases=results))


if __name__=='__main__': main()
