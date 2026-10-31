"""V2 attribution validation on frozen D4/D5 data and held-out interventions."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json
from core.football_events import analyze
from core.football_events_v2 import analyze_v2
from scripts.validate_event_counterfactuals import replay,register_fixtures


def check(task):
    register_fixtures()
    folder,case,event=task
    rows=[json.loads(s) for s in (Path(folder)/(case['id']+'.jsonl')).read_text().splitlines()]
    base=replay(case,rows,event,False); other=replay(case,rows,event,True)
    assert [r['step'] for r in base['states']]==[r['step'] for r in other['states']]
    delta=max(float(np.linalg.norm(np.asarray(a['ball'][:2])-np.asarray(b['ball'][:2]))) for a,b in zip(base['states'],other['states']))
    return dict(case=case['id'],event=event,max_difference=delta,supported=delta>.005,eligible=not event['ambiguous'],baseline_error=base['max_baseline_error'])


def main():
    output=Path('results/e7_preflight'); output.mkdir(exist_ok=True)
    folders=[Path('results/d4_event_validation'),Path('results/d4_event_validation/assist_fixtures'),Path('results/d5_e6_shots')]
    diagnostics=[]; tasks=[]
    frozen=output/'events_v2_initial.json'
    selected={(c['case'],c['event']['id']) for c in json.loads(frozen.read_text())['checks']} if frozen.exists() else None
    for folder in folders:
        cases=json.loads((folder/'plan.json').read_text())['cases']
        for case in cases:
            rows=[json.loads(s) for s in (folder/(case['id']+'.jsonl')).read_text().splitlines()]
            old=analyze(rows); new=analyze_v2(rows)
            old_kicks=[e for e in old if e['kind']=='kick_candidate']
            new_kicks=[e for e in new if e['kind']=='kick_candidate']
            assert len(old_kicks)==len(new_kicks)
            changed=0
            for a,b in zip(old_kicks,new_kicks):
                assert {k:v for k,v in a.items() if k not in ('id','request_steps','ambiguous')}=={k:v for k,v in b.items() if k not in ('id','request_steps','ambiguous')}
                if a.get('request_steps')!=b.get('request_steps'): changed+=1
            diagnostics.append(dict(case=case['id'],events=len(new),changed_groups=changed))
            candidates=[e for e in new if e['kind']=='kick_candidate' and not e['ambiguous']]
            if selected is not None:
                chosen=[b for a,b in zip(old_kicks,new_kicks) if (case['id'],a['id']) in selected]
            elif folder.name=='d5_e6_shots':
                # Regression case plus all first contacts from the two seeds not
                # used to discover the missing request (eight held-out games).
                chosen=candidates[:1] if case['seed']!=2026111300 or case['id']=='control_left_2026111300' else []
            else:
                chosen=candidates[:2]
            tasks.extend((str(folder),case,e) for e in chosen)
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        checks=list(pool.map(check,tasks))
    atomic_write_json(output/'events_v2.json',dict(trajectories=diagnostics,checks=checks,
        tested=len(checks),supported=sum(x['supported'] for x in checks),contact_events_unchanged=True,
        eligible=sum(x['eligible'] for x in checks),eligible_supported=sum(x['eligible'] and x['supported'] for x in checks),
        note='D4 regression plus D5 missing-request regression and first contacts of seeds 2026111301/2. No precision/recall claim.'))
    print(json.dumps(dict(tested=len(checks),supported=sum(x['supported'] for x in checks),
                         unsupported=[(x['case'],x['event']['step']) for x in checks if not x['supported']]),indent=2))


if __name__=='__main__': main()
