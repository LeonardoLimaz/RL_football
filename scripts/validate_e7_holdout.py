"""New-seed validation after freezing V2: first eligible contact per match."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json
from core.football_events_v2 import analyze_v2
from scripts.collect_event_validation import collect
from scripts.validate_e7_events import check
from scripts.run_curriculum_experiment import sha


def main():
    root=Path('results/e7_preflight/holdout'); root.mkdir(exist_ok=True)
    cases=[dict(id=f'{arm}_{side}_{seed}',scenario='5_vs_5',limit=3001,seed=seed,side=side,
                policy=f'submissions/e6_credit_seed1_{arm}')
           for seed in (2026111303,2026111304) for arm in ('control','credit') for side in ('left','right')]
    plan=dict(cases=cases,detector_sha256=sha('core/football_events_v2.py'),selection='First non-ambiguous candidate per match, no replacement if unsupported')
    path=root/'plan.json'
    if path.exists(): assert json.loads(path.read_text())==plan
    else: atomic_write_json(path,plan)
    tasks=[]; counts=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(collect,c,root) for c in cases]
        for f in jobs: f.result()
        for c in cases:
            rows=[json.loads(s) for s in (root/(c['id']+'.jsonl')).read_text().splitlines()]
            contacts=[e for e in analyze_v2(rows) if e['kind']=='kick_candidate']
            eligible=[e for e in contacts if not e['ambiguous']]
            counts.append(dict(case=c['id'],contacts=len(contacts),eligible=len(eligible)))
            if eligible: tasks.append((str(root),c,eligible[0]))
        results=list(pool.map(check,tasks))
    atomic_write_json(root/'summary.json',dict(counts=counts,tested=len(results),supported=sum(r['supported'] for r in results),checks=results,
        note='New diagnostic seeds after V2 freeze; selected candidates, not global precision/recall.'))
    print(json.dumps(dict(tested=len(results),supported=sum(r['supported'] for r in results))))


if __name__=='__main__': main()
