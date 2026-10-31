"""Exploratory follow-up for unsupported D5 request-group interventions.

Expand only over immediately preceding consecutive shot commands by the same
player, ignoring the detector's near-ball filter. Does not change the detector.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json
from scripts.validate_event_counterfactuals import replay


def main():
    root=Path('results/d5_e6_shots')
    plan=json.loads((root/'plan.json').read_text())
    checks=json.loads((root/'counterfactuals/summary.json').read_text())
    cases={c['id']:c for c in plan['cases']}; findings=[]
    for result in checks['results']:
        if result['supported']: continue
        case=cases[result['case']]
        rows=[json.loads(s) for s in (root/(case['id']+'.jsonl')).read_text().splitlines()]
        event=dict(result['event']); steps=list(event['request_steps']); start=min(steps)-1
        while start>=0 and rows[start]['action']==12 and rows[start]['before']['active']==event['player']:
            steps.insert(0,start); start-=1
        event['request_steps']=steps
        base=replay(case,rows,event,False); counter=replay(case,rows,event,True)
        assert [s['step'] for s in base['states']]==[s['step'] for s in counter['states']]
        difference=max(float(np.linalg.norm(np.asarray(a['ball'][:2])-np.asarray(b['ball'][:2])))
                       for a,b in zip(base['states'],counter['states']))
        added=[]
        for step in set(steps)-set(result['event']['request_steps']):
            raw=rows[step]['before']
            added.append(dict(step=step,distance=float(np.linalg.norm(np.asarray(raw['ball'][:2])-np.asarray(raw['left_team'][event['player']])))))
        findings.append(dict(case=case['id'],original_requests=result['event']['request_steps'],expanded_requests=steps,
            added=added,baseline=base,counterfactual=counter,max_ball_xy_difference=difference,supported=difference>.005))
    atomic_write_json(root/'counterfactuals/expanded_requests.json',dict(exploratory=True,findings=findings,
        note='Selected after initial null intervention. Expanded group, not individual command test. Original diagnostic retained.'))
    print(json.dumps(findings,indent=2))


if __name__=='__main__': main()
