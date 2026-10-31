"""E7: matched E6 continuation; three-distance curriculum versus legacy mix."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import signal
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.checkpoint import latest_checkpoint_path
from core.config_loader import load_config
from core.file_io import atomic_write_json
from scripts.train_approach_curriculum import train_arm,SOURCE
from scripts.evaluate_e7 import evaluate_academies,summarize_academies,evaluate_field
from scripts.run_curriculum_experiment import command,sha,experiment_lock,check_stop,PauseExperiment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--smoke',action='store_true')
    cli=p.parse_args(); root=cli.root; root.mkdir(parents=True,exist_ok=True)
    budget=8192 if cli.smoke else 393216; count=1 if cli.smoke else 20
    files=['scripts/run_approach_experiment.py','scripts/train_approach_curriculum.py','scripts/e7_collector.py',
           'scripts/evaluate_e7.py','scripts/train_episode_credit.py','core/football_events.py','core/football_events_v2.py',
           'core/football_credit.py','core/football_features.py','core/checkpoint.py','envs/custom_envs/gfootball.py',
           'algorithms/ppo.py','networks/discrete_actor_critic.py','scripts/export_submission.py',
           'scripts/compare_football_models.py','scripts/summarize_model_comparison.py',
           'scripts/validate_event_counterfactuals.py','scripts/collect_event_validation.py']
    files+= [str(p).replace('\\','/') for p in sorted(Path('scripts/event_scenarios').glob('*.py'))]
    validation=json.loads(Path('results/e7_preflight/events_v2.json').read_text())
    assert validation['contact_events_unchanged'] and validation['eligible']==validation['eligible_supported']>0
    holdout=json.loads(Path('results/e7_preflight/holdout/summary.json').read_text())
    assert holdout['tested']==holdout['supported']==8
    assert json.loads(Path('results/e7_preflight/holdout/plan.json').read_text())['detector_sha256']==sha('core/football_events_v2.py')
    plan=dict(schema_version=1,smoke=cli.smoke,budget_per_arm=budget,training_seed=73,
        source=str(SOURCE),source_sha256=sha(SOURCE),code_sha256={f:sha(f) for f in files},
        base_config_sha256=sha('configs/ppo_football_shaping.yml'),
        detector_validation_sha256=sha('results/e7_preflight/events_v2.json'),
        detector_holdout_sha256=sha('results/e7_preflight/holdout/summary.json'),
        scenarios_probe_sha256=sha('results/e7_preflight/scenarios.json'),
        comparison='Both copy E6-credit actor, critic and Adam; both scoring + bounded V2 goal/assist credit.',
        control='Uniform random legacy scenario per episode',
        curriculum='25% legacy episodes; 75% active-keeper exercises near/mid/far at budget thirds; fixed schedule',
        max_overshoot_per_boundary=2628,eval_episodes_per_scenario_mode=count,
        selection='Final checkpoint, no best-checkpoint selection; 280 arena matches plus 12 raw 5v5 diagnostic games in production')
    with experiment_lock(root):
        if (root/'plan.json').exists(): assert json.loads((root/'plan.json').read_text())==plan,'Source/plan changed; use new root'
        else: atomic_write_json(root/'plan.json',plan)
        state=json.loads((root/'state.json').read_text()) if (root/'state.json').exists() else dict(arms={})
        if state.get('complete'): print('Already complete'); return
        def status(value,**kw):
            path=root/'experiment_status.json'
            previous=json.loads(path.read_text()) if path.exists() else {}
            previous.pop('error',None)
            atomic_write_json(path,dict(previous,state=value,**kw,updated_at=datetime.now(timezone.utc).isoformat()))
        for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,lambda *_:(root/'STOP').touch())
        results=Path('results')/root.name; results.mkdir(parents=True,exist_ok=True)
        try:
            check_stop(root); status('evaluating',arm='E6',scenario='frozen_source')
            evaluate_academies(root,SOURCE,'E6',results/'academies',count)
            for arm in ('control','curriculum'):
                check_stop(root); entry=state['arms'].get(arm,{})
                if entry.get('complete'):
                    assert sha(entry['checkpoint'])==entry['checkpoint_sha256']; continue
                args,_=load_config('configs/ppo_football_shaping.yml')
                args.seed=73; args.env_id='GFootball/academy_empty_goal_close-v0'
                args.env_kwargs=dict(args.env_kwargs,features='enhanced139',rewards='scoring')
                args.total_timesteps=budget; args.checkpoint_every=16384
                run,complete=train_arm(root,arm,args,budget,cli.smoke)
                entry['run']=run.as_posix(); state['arms'][arm]=entry
                if complete:
                    ckpt=latest_checkpoint_path(run)
                    entry.update(complete=True,checkpoint=ckpt.as_posix(),checkpoint_sha256=sha(ckpt))
                atomic_write_json(root/'state.json',state)
                if not complete: raise PauseExperiment()
            submissions={}
            for arm,entry in state['arms'].items():
                check_stop(root)
                run_status=json.loads((Path(entry['run'])/'status.json').read_text())
                status('exporting',arm=arm,active_run=entry['run'],arm_steps=run_status['env_steps'])
                folder=Path('submissions')/f'{root.name}_{arm}'
                if not folder.exists():
                    staging=folder.with_name(folder.name+'.exporting')
                    if staging.exists(): shutil.rmtree(staging)
                    command('scripts/export_submission.py',entry['run'],'--out',staging,'--checkpoint','latest','--team',f'e7-{arm}')
                    staging.rename(folder)
                assert json.loads((folder/'weights/source.json').read_text())['sha256']==entry['checkpoint_sha256']
                check=results/f'check_{arm}.json'
                if not check.exists(): command('-m','arena.check',folder,'--json',check)
                assert json.loads(check.read_text())['verdict']=='PASS'
                submissions[arm]=folder
                status('evaluating',arm=arm,scenario='six_academies')
                evaluate_academies(root,Path(entry['checkpoint']),arm,results/'academies',count)
            summarize_academies(results/'academies',count)
            if not cli.smoke:
                check_stop(root); status('arena')
                command('scripts/compare_football_models.py','--baseline',submissions['control'],'--candidate',submissions['curriculum'],
                    '--baseline-label','control','--candidate-label','curriculum','--reference','submissions/e6_credit_seed1_credit',
                    '--reference-label','E6','--seed-start',902000,'--out',results,'--workers',4,'--stop-file',root/'STOP')
                check_stop(root)
                command('scripts/summarize_model_comparison.py','--results',results,'--baseline-run',state['arms']['control']['run'],
                        '--candidate-run',state['arms']['curriculum']['run'])
                status('evaluating',scenario='raw_5v5_diagnostics')
                evaluate_field(root,submissions,results/'field')
            state.update(complete=True,results=str(results)); atomic_write_json(root/'state.json',state); status('completed')
        except PauseExperiment:
            (root/'STOP').unlink(missing_ok=True); status('paused')
        except BaseException as exc:
            status('failed',error=repr(exc)); raise


if __name__=='__main__': main()
