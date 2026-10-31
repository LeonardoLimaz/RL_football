"""E6: paired goal/assist credit pilot, checkpoints, evaluations and arena."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import shutil
import signal
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.checkpoint import load_checkpoint,latest_checkpoint_path
from core.config_loader import load_config
from core.file_io import atomic_write_json
from core.football_credit import episode_credit
from scripts.run_curriculum_experiment import command,sha,experiment_lock,check_stop,PauseExperiment
from scripts.train_episode_credit import train_arm,initialize_worker,collect_batch,SCENARIOS


def evaluate_academies(root,run,arm,out,count=20):
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=latest_checkpoint_path(run)
    weights={k:v.numpy() for k,v in load_checkpoint(checkpoint)['algorithm']['agent_state_dict'].items()}
    plan=dict(checkpoint_sha256=sha(checkpoint),scenarios=SCENARIOS,episodes_per_scenario_mode=count,
              modes=['argmax','sampling'],seed_start=2026111200)
    signature=out/f'{arm}_plan.json'
    if signature.exists():
        assert json.loads(signature.read_text())==json.loads(json.dumps(plan))
    else:
        atomic_write_json(signature,plan)
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=initialize_worker) as pool:
        # Submit a bounded wave, so STOP waits for at most four episodes.
        tasks=[(scenario,mode,i) for scenario in SCENARIOS for mode in ('argmax','sampling') for i in range(count)]
        for offset in range(0,len(tasks),4):
            check_stop(root)
            jobs={}
            for scenario,mode,i in tasks[offset:offset+4]:
                target=out/f'{arm}_{scenario}_{mode}_{i}.json'
                if target.exists():
                    continue
                future=pool.submit(collect_batch,weights,i,1,plan['seed_start']-10000,1,mode=='argmax',True,scenario)
                jobs[future]=(target,scenario,mode,i)
            for future in as_completed(jobs):
                target,scenario,mode,i=jobs[future]
                episodes,_=future.result(); ep=episodes[0]
                _,credit=episode_credit(ep['rewards'],ep['actions'],ep['players'],ep['events'],False)
                atomic_write_json(target,dict(arm=arm,scenario=scenario,mode=mode,index=i,seed=ep['seed'],
                    steps=len(ep['actions']),score=float(ep['rewards'].sum()),
                    commands=dict(Counter(map(int,ep['actions']))),events=dict(Counter(e['kind'] for e in ep['events'])),
                    **credit))
    print(f'Academy evaluation completed: {arm}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    cli=parser.parse_args()
    root=cli.root; root.mkdir(parents=True,exist_ok=True)
    budget=4096 if cli.smoke else 262144
    files=['scripts/run_credit_experiment.py','scripts/train_episode_credit.py','core/football_credit.py',
           'core/football_events.py','core/football_features.py','envs/custom_envs/gfootball.py',
           'networks/discrete_actor_critic.py','algorithms/ppo.py','scripts/event_scenarios/d4_pass_empty.py',
           'scripts/export_submission.py']
    plan=dict(schema_version=1,seed=1,target_real_steps_per_arm=budget,smoke=cli.smoke,
              max_budget_overshoot=4*(256+401),base_config_sha256=sha('configs/ppo_football_shaping.yml'),
              code_sha256={p:sha(p) for p in files},scenarios=list(SCENARIOS),
              reward='scoring; credit arm adds 0.2 per goal-linked shot and 0.2 per direct assist, split over request group',
              collector='Complete episodes, frozen policy for each batch, >=256 steps per worker, four workers',
              initialization='Fresh seed1 in both arms; enhanced139; no mask; no transfer',
              evaluation='Fixed final budget, 240 academy episodes and 280 arena games; exploratory transfer')
    with experiment_lock(root):
        if (root/'plan.json').exists():
            assert json.loads((root/'plan.json').read_text())==plan,'Source/plan changed; use another root'
        else:
            atomic_write_json(root/'plan.json',plan)
        state=json.loads((root/'state.json').read_text()) if (root/'state.json').exists() else dict(arms={})
        if state.get('complete'):
            print('Already complete'); return
        def status(value,**kwargs):
            path=root/'experiment_status.json'
            previous=json.loads(path.read_text()) if path.exists() else {}
            atomic_write_json(path,dict(previous,state=value,**kwargs,updated_at=datetime.now(timezone.utc).isoformat()))
        def stop(sig,frame):
            (root/'STOP').touch()
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,stop)
        try:
            for arm in ('control','credit'):
                check_stop(root)
                entry=state['arms'].get(arm,{})
                if entry.get('complete'):
                    assert sha(entry['checkpoint'])==entry['checkpoint_sha256']; continue
                args,_=load_config('configs/ppo_football_shaping.yml')
                args.env_id='GFootball/academy_empty_goal_close-v0'
                args.env_kwargs=dict(args.env_kwargs,features='enhanced139',rewards='scoring')
                args.total_timesteps=budget
                args.checkpoint_every=16384
                run,complete=train_arm(root,arm,args,budget,cli.smoke)
                entry.update(run=run.as_posix())
                state['arms'][arm]=entry
                atomic_write_json(root/'state.json',state)
                if not complete:
                    raise PauseExperiment()
                ckpt=latest_checkpoint_path(run)
                entry.update(complete=True,checkpoint=ckpt.as_posix(),checkpoint_sha256=sha(ckpt))
                atomic_write_json(root/'state.json',state)
            results=Path('results')/root.name
            results.mkdir(parents=True,exist_ok=True)
            submissions={}
            for arm,entry in state['arms'].items():
                check_stop(root)
                run_status=json.loads((Path(entry['run'])/'status.json').read_text())
                status('exporting',arm=arm,active_run=entry['run'],arm_steps=run_status['env_steps'])
                folder=Path('submissions')/f'{root.name}_{arm}'
                if not folder.exists():
                    staging=folder.with_name(folder.name+'.exporting')
                    if staging.exists():
                        shutil.rmtree(staging)
                    command('scripts/export_submission.py',entry['run'],'--out',staging,'--checkpoint','latest','--team',f'e6-{arm}')
                    staging.rename(folder)
                assert json.loads((folder/'weights/source.json').read_text())['sha256']==entry['checkpoint_sha256']
                check=results/f'check_{arm}.json'
                if not check.exists():
                    command('-m','arena.check',folder,'--json',check)
                assert json.loads(check.read_text())['verdict']=='PASS'
                submissions[arm]=folder
                status('evaluating_academies',arm=arm)
                evaluate_academies(root,Path(entry['run']),arm,results/'academies',1 if cli.smoke else 20)
            if not cli.smoke:
                check_stop(root); status('arena')
                command('scripts/compare_football_models.py','--baseline',submissions['control'],'--candidate',submissions['credit'],
                    '--baseline-label','control','--candidate-label','credit',
                    '--reference','submissions/e4_observation_seed1_features','--reference-label','E4',
                    '--seed-start',2026111300,'--out',results,'--workers',4,'--stop-file',root/'STOP')
                check_stop(root)
                command('scripts/summarize_model_comparison.py','--results',results,
                    '--baseline-run',state['arms']['control']['run'],'--candidate-run',state['arms']['credit']['run'])
                rows=[json.loads(p.read_text()) for p in (results/'academies').glob('*.json') if not p.name.endswith('_plan.json')]
                academy=[]
                for arm in ('control','credit'):
                    for scenario in SCENARIOS:
                        for mode in ('argmax','sampling'):
                            selected=[r for r in rows if (r['arm'],r['scenario'],r['mode'])==(arm,scenario,mode)]
                            assert len(selected)==20
                            academy.append(dict(arm=arm,scenario=scenario,mode=mode,episodes=20,
                                goal_rate=float(np.mean([r['score']>0 for r in selected])),
                                goal_credits=sum(r['goal_credits'] for r in selected),assist_credits=sum(r['assist_credits'] for r in selected)))
                atomic_write_json(results/'academy_summary.json',dict(summary=academy,note='One training seed; held-out episode seeds; development evaluation'))
            state.update(complete=True,results=results.as_posix())
            atomic_write_json(root/'state.json',state); status('completed')
        except PauseExperiment:
            (root/'STOP').unlink(missing_ok=True); status('paused')
        except BaseException as exc:
            status('failed',error=repr(exc)); raise


if __name__=='__main__':
    main()
