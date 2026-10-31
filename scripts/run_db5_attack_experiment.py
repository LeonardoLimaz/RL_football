"""Run both E9 arms and their direct comparison; resume safely with the same command."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import signal
import subprocess
import sys
import time
from core.file_io import atomic_write_json
from scripts.train_db5_attack import lock_run, SOURCE
from scripts.db5_runtime import sha
from scripts.db5_attack_runtime import evaluate_match


def read_progress(path, previous=None, attempts=5):
    """A Windows bind mount can briefly hide a file during atomic replacement.

    Reading telemetry must never terminate the training subprocess. Keep the
    last valid record if bounded retries fail; its original timestamp remains.
    """
    for attempt in range(attempts):
        try:
            record=json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(record,dict): raise ValueError('Expected status object')
            return record
        except (OSError,ValueError) as error:
            if attempt+1 < attempts:
                time.sleep(.05*(attempt+1))
            else:
                print(f'Status read delayed: {path}: {error}; retaining last valid record',flush=True)
    return dict(previous or {})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--smoke',action='store_true')
    p.add_argument('--pause-after-updates',type=int,default=0)
    args=p.parse_args(); root=args.root; root.mkdir(parents=True,exist_ok=True)
    budget=8192 if args.smoke else 2097152
    plan=dict(experiment='E9 paired attack continuation',smoke=args.smoke,budget_per_arm=budget,
        source=str(SOURCE),source_sha256=sha(SOURCE),diagnostic_sha256=sha('results/d7_db5_attack/summary.json'),
        seed=97,arms=['control','attack'],fixed_opponents=True,
        comparison='Package effect: potential shaping + entropy schedule; no isolated causal claim per component',
        source_hashes={f:sha(f) for f in ['scripts/run_db5_attack_experiment.py','scripts/train_db5_attack.py',
            'scripts/db5_attack_runtime.py','core/db5_attack_reward.py']})
    with lock_run(root):
        if (root/'plan.json').exists():
            assert json.loads((root/'plan.json').read_text())==plan,'Plan/source changed; use a new root'
        else: atomic_write_json(root/'plan.json',plan)
        def status(state,**kwargs):
            atomic_write_json(root/'experiment_status.json',dict(experiment='E9: controle vs ataque',state=state,
                updated_at=datetime.now(timezone.utc).isoformat(),**kwargs))
        for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,lambda *_:(root/'STOP').touch())
        for phase,arm in enumerate(plan['arms'],1):
            run=root/arm
            if (root/'STOP').exists(): status('paused',arm=arm,active_run=str(run)); return
            if (run/'STOP').exists():
                status('paused',arm=arm,active_run=str(run),reason='Arm STOP requires review/removal'); return
            command=[sys.executable,'-u','-m','scripts.train_db5_attack','--run',str(run),'--arm',arm,
                '--steps',str(budget),'--eval-every',str(4096 if args.smoke else 262144),
                '--eval-seeds',str(1 if args.smoke else 2),'--final-eval-seeds',str(1 if args.smoke else 20),
                '--checkpoint-every',str(1024 if args.smoke else 16384)]
            if args.pause_after_updates: command+=['--pause-after-updates',str(args.pause_after_updates)]
            child=subprocess.Popen(command)
            saved={}
            while child.poll() is None:
                if (root/'STOP').exists():
                    run.mkdir(exist_ok=True); (run/'STOP').touch()
                saved=read_progress(run/'status.json',saved)
                try:
                    status(saved.get('state','running'),arm=arm,phase=phase,active_run=str(run),
                           arm_steps=saved.get('global_step',0),arm_budget=budget,scenario='5_vs_5')
                except OSError as error:
                    print(f'Monitor status write delayed: {error}; training continues',flush=True)
                time.sleep(3)
            saved=read_progress(run/'status.json',saved)
            if child.returncode != 0:
                status('failed',arm=arm,active_run=str(run),error=saved.get('error',f'Child exit {child.returncode}'))
                raise RuntimeError(f'{arm} failed')
            if saved.get('state')!='completed':
                status('paused',arm=arm,active_run=str(run)); return
        best={arm:json.loads((root/arm/'best.json').read_text())['submission'] for arm in plan['arms']}
        out=root/'head_to_head'; out.mkdir(exist_ok=True)
        games=2 if args.smoke else 40
        tasks=[(best['attack'],best['control'],6983000+i//2,'left' if i%2==0 else 'right') for i in range(games)]
        records=[]; pending=[]
        for i,task in enumerate(tasks):
            file=out/f'match_{i:03d}.json'
            if file.exists(): records.append(json.loads(file.read_text()))
            else: pending.append((file,task))
        with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
            futures={pool.submit(evaluate_match,task):file for file,task in pending}
            for future in as_completed(futures):
                record=future.result(); atomic_write_json(futures[future],record); records.append(record)
                status('evaluating',arm='attack vs control',active_run=str(root/'attack'),matches_done=len(records),matches_total=games)
                if (root/'STOP').exists():
                    for future in futures: future.cancel()
                    status('paused',active_run=str(root/'attack')); return
        summary=dict(games=len(records),attack_wins=sum(r['goals_for']>r['goals_against'] for r in records),
            draws=sum(r['goals_for']==r['goals_against'] for r in records),
            control_wins=sum(r['goals_for']<r['goals_against'] for r in records),
            attack_goals=sum(r['goals_for'] for r in records),control_goals=sum(r['goals_against'] for r in records),
            submissions=best)
        atomic_write_json(out/'summary.json',summary)
        status('completed',arm='both',phase=2,active_run=str(root/'attack'),arm_steps=budget,arm_budget=budget)


if __name__=='__main__': main()
