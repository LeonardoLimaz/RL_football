"""Paired E0/E2 evaluation against anchors and each other, resumable by match."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_action_selection import BehaviorAgent


def make_schedule(seed_count=20, seed_start=2026102600, baseline='E0', candidate='E2', reference=None):
    tasks=[]
    pairs=[(baseline,'random'),(baseline,'builtin'),(candidate,'random'),(candidate,'builtin'),(candidate,baseline)]
    if reference:
        pairs.extend([(baseline,reference),(candidate,reference)])
    for i in range(seed_count):
        for variant,opponent in pairs:
            for side in ('left','right'):
                tasks.append(dict(id=f'{i}-{variant}-{opponent}-{side}',env_seed=seed_start+i,
                                  variant=variant,opponent=opponent,side=side))
    random.Random(2601).shuffle(tasks)
    return tasks


def fingerprint(folder):
    return {p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}


def play_task(task, agents):
    from arena.agents import RemoteAgent, make_agent
    from arena.match import play_match
    with RemoteAgent(agents[task['variant']],stderr=subprocess.DEVNULL) as inner, \
            make_agent(agents.get(task['opponent'],task['opponent']),seed=task['env_seed'],stderr=subprocess.DEVNULL) as opponent:
        policy=BehaviorAgent(inner)
        left,right=(policy,opponent) if task['side']=='left' else (opponent,policy)
        result=play_match(left,right,seed=task['env_seed'])
        gf,ga=(result.goals_left,result.goals_right) if task['side']=='left' else (result.goals_right,result.goals_left)
        return dict(task,match=asdict(result),behavior=dict(policy.counts),goals_for=gf,goals_against=ga)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--baseline-label',default='E0')
    parser.add_argument('--candidate-label',default='E2')
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--reference-label',default='reference')
    parser.add_argument('--seed-start',type=int,default=2026102600)
    parser.add_argument('--stop-file',type=Path)
    args=parser.parse_args()
    labels=[args.baseline_label,args.candidate_label]+([args.reference_label] if args.reference else [])
    assert len(labels)==len(set(labels)) and not set(labels)&{'random','builtin'}
    assert args.workers > 0
    agents={args.baseline_label:str(args.baseline),args.candidate_label:str(args.candidate)}
    if args.reference:
        agents[args.reference_label]=str(args.reference)
    from arena.agents import read_manifest
    assert all(read_manifest(Path(p)).deterministic for p in agents.values())
    args.out.mkdir(parents=True,exist_ok=True)
    schedule=dict(tasks=make_schedule(seed_start=args.seed_start,baseline=args.baseline_label,
                                     candidate=args.candidate_label,reference=args.reference_label if args.reference else None),agents=agents,
                  hashes={name:fingerprint(Path(p)) for name,p in agents.items()},
                  note='20 environment seeds, both sides; argmax for both checkpoints; development evaluation.')
    if labels!=['E0','E2']:
        schedule['labels']=dict(baseline=args.baseline_label,candidate=args.candidate_label,
                               reference=args.reference_label if args.reference else None)
    path=args.out/'schedule.json'
    if path.exists():
        assert json.loads(path.read_text())==schedule,'Changed schedule or submission; use a new output folder'
    else:
        path.write_text(json.dumps(schedule,indent=2),encoding='utf-8')
    log=args.out/'matches.jsonl'
    existing=[json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    done={r['id'] for r in existing}
    assert len(done)==len(existing)
    assert done <= {t['id'] for t in schedule['tasks']}
    tasks=[t for t in schedule['tasks'] if t['id'] not in done]
    print(f'{len(tasks)} games remaining; {len(done)} saved; {args.workers} workers',flush=True)
    with log.open('a',encoding='utf-8') as stream, ProcessPoolExecutor(
            max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending=iter(tasks)
        def stopping():
            return args.stop_file is not None and args.stop_file.exists()
        futures=set()
        for _ in range(args.workers):
            task=next(pending,None)
            if task is not None and not stopping():
                futures.add(pool.submit(play_task,task,agents))
        completed=len(done)
        while futures:
            finished,futures=wait(futures,return_when=FIRST_COMPLETED)
            for future in finished:
                row=future.result()
                stream.write(json.dumps(row)+'\n'); stream.flush()
                completed+=1
                print(f"[{completed}/{len(schedule['tasks'])}] {row['id']}: {row['goals_for']}-{row['goals_against']} forfeit={row['match']['forfeit']!r}",flush=True)
                if not stopping():
                    task=next(pending,None)
                    if task is not None:
                        futures.add(pool.submit(play_task,task,agents))
    print('Evaluation completed.' if completed==len(schedule['tasks']) else 'Evaluation paused.',flush=True)


if __name__=='__main__':
    main()
