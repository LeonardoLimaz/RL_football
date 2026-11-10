"""Evaluate a frozen submission against a versioned schedule in paired full matches."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

from core.file_io import atomic_write_json
from scripts.db5_attack_runtime import evaluate_match
from scripts.db5_runtime import sha
from scripts.front_c_train import Paused


def fingerprint(spec):
    if spec in ('builtin', 'random'):
        return spec
    root = Path(spec)
    if not (root/'manifest.yml').is_file() or not (root/'agent.py').is_file():
        raise ValueError(f'Invalid submission: {root}')
    # Hash inference files, excluding verification receipts and probe recordings.
    files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*'))
             if p.is_file() and '__pycache__' not in p.parts and p.name not in
             ('probe.pkl','source.json','export_complete.json','check_full.json','check_probe.json')}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def summarize(rows):
    result = {}
    for name in sorted({r['opponent'] for r in rows}):
        group = [r for r in rows if r['opponent'] == name]
        margins = [r['goals_for']-r['goals_against'] for r in group]
        wins, draws = sum(m>0 for m in margins), sum(m==0 for m in margins)
        result[name] = dict(games=len(group),wins=wins,draws=draws,losses=len(group)-wins-draws,
            goals_for=sum(r['goals_for'] for r in group), goals_against=sum(r['goals_against'] for r in group),
            score=(wins+.5*draws)/len(group), goal_diff=sum(margins)/len(group),
            football_counters={k:sum(r['football_counters'][k] for r in group)
                              for k in group[0]['football_counters']})
    return result


def evaluate(candidate, opponents, seeds, out, workers, stop=None, monitor=None):
    from importlib.metadata import version
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidate = str(candidate)
    if not seeds or len(seeds)!=len(set(seeds)) or not opponents or len(opponents)!=len(set(opponents)):
        raise ValueError('Use nonempty, unique opponents and game seeds')
    hashes = {s:fingerprint(s) for s in set([candidate]+list(opponents))}
    schedule = dict(candidate=candidate, opponents=opponents, hashes=hashes, seeds=seeds,
                    sides=['left','right'], mode='exported act', scenario='5_vs_5', gfootball=version('gfootball'),
                    evaluator=sha('scripts/evaluate_population.py'), runtime=sha('scripts/db5_attack_runtime.py'))
    path = out/'schedule.json'
    if path.exists() and json.loads(path.read_text()) != schedule:
        raise ValueError(f'Schedule or policy changed in {out}')
    atomic_write_json(path,schedule)
    digest = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
    pending, rows = [], []
    for i, opponent in enumerate(opponents):
        for seed in seeds:
            for side in schedule['sides']:
                f=out/f'match_{i}_{seed}_{side}.json'
                if f.exists():
                    row=json.loads(f.read_text())
                    if (row.get('schedule_sha256'),row.get('candidate'),row.get('opponent'),row.get('seed'),row.get('candidate_side')) != (digest,candidate,opponent,seed,side):
                        raise ValueError(f'Invalid cached match {f}')
                    rows.append(row)
                else:
                    pending.append((f,(candidate,opponent,seed,side)))
    total=len(rows)+len(pending)
    if pending:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
            jobs={pool.submit(evaluate_match, task):file for file,task in pending}
            for job in as_completed(jobs):
                try:
                    row=job.result()
                except Exception as exc:
                    atomic_write_json(out/'error.json',dict(match=jobs[job].name,error=str(exc)))
                    raise
                row['schedule_sha256']=digest
                atomic_write_json(jobs[job],row)
                rows.append(row)
                if monitor: monitor(len(rows),total)
                if stop and stop.exists():
                    for other in jobs: other.cancel()
                    raise Paused()
    summary=summarize(rows)
    atomic_write_json(out/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',required=True)
    parser.add_argument('--schedule',type=Path,required=True,help='JSON with opponents (paths/specs) and seeds (integers)')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    plan=json.loads(args.schedule.read_text())
    print(json.dumps(evaluate(args.candidate,plan['opponents'],plan['seeds'],args.out,args.workers),indent=2))

if __name__ == '__main__':
    main()
