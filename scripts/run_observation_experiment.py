"""E4: isolated enhanced139 ablation, fixed budget, durable resume and arena."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.checkpoint import latest_checkpoint_path
from core.config_loader import load_config
from core.file_io import atomic_write_json
from scripts.run_curriculum_experiment import (PhasePPO, PauseExperiment, check_stop,
                                               command, experiment_lock, sha, SOURCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--smoke',action='store_true')
    cli = parser.parse_args()
    root = cli.root
    root.mkdir(parents=True,exist_ok=True)
    budget = 4096 if cli.smoke else 2097152
    reuse = cli.seed == 1 and not cli.smoke
    code_files = ['core/football_features.py','envs/custom_envs/gfootball.py',
                  'algorithms/ppo.py','networks/discrete_actor_critic.py','scripts/export_submission.py',
                  'scripts/run_observation_experiment.py']
    plan = dict(schema_version=1,seed=cli.seed,budget_per_arm=budget,smoke=cli.smoke,
                base_config='configs/ppo_football_shaping.yml',base_config_sha256=sha('configs/ppo_football_shaping.yml'),
                features='enhanced139',control='simple115v2',reuse_E2_seed1=reuse,
                control_sha256=sha(SOURCE) if reuse else None,
                code_sha256={p:sha(p) for p in code_files},
                initialization='fresh per arm; no E2/E3 warm start',
                selection='fixed final checkpoint; development evaluation, not final tournament estimate')
    with experiment_lock(root):
        if (root/'plan.json').exists():
            assert json.loads((root/'plan.json').read_text()) == plan, 'Plan or source changed; use a new root'
        else:
            atomic_write_json(root/'plan.json',plan)
        state = json.loads((root/'state.json').read_text()) if (root/'state.json').exists() else dict(arms={})
        if state.get('complete'):
            print('Already complete'); return
        def status(**fields):
            path = root/'experiment_status.json'
            previous = json.loads(path.read_text()) if path.exists() else {}
            atomic_write_json(path,dict(previous,**fields,updated_at=datetime.now(timezone.utc).isoformat()))
        def stop(signum, frame):
            (root/'STOP').touch()
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,stop)
        try:
            for index,arm in enumerate(['control','features']):
                check_stop(root)
                entry = state['arms'].get(arm,{})
                if entry.get('complete'):
                    assert sha(entry['checkpoint']) == entry['checkpoint_sha256']
                    continue
                if arm == 'control' and reuse:
                    entry = dict(run=SOURCE.parent.as_posix(),checkpoint=SOURCE.as_posix(),
                                 checkpoint_sha256=sha(SOURCE),complete=True,reused=True)
                else:
                    resume = Path(entry['run']) if entry else None
                    args,_ = load_config(str(resume/'config.yml') if resume else plan['base_config'])
                    if not resume:
                        args.seed = cli.seed
                        args.exp_name = f'{root.name}_{arm}'
                        args.total_timesteps = budget
                        if arm == 'features':
                            args.env_kwargs = dict(args.env_kwargs,features='enhanced139')
                    context = dict(experiment=root.name,arm=arm,phase=index+1,scenario='5_vs_5',
                                   offset=0,arm_budget=budget,phase_budget=budget)
                    ppo = PhasePPO(args,resume,root,context)
                    try:
                        ppo.initialize()
                        if not resume:
                            ppo._save_progress()
                            entry = dict(run=ppo.run_dir.as_posix())
                            state['arms'][arm] = entry
                            atomic_write_json(root/'state.json',state)
                        ppo.train()
                        if json.loads((ppo.run_dir/'status.json').read_text())['state'] == 'paused':
                            raise PauseExperiment()
                        checkpoint = latest_checkpoint_path(ppo.run_dir)
                        assert ppo.global_step == budget
                        entry.update(complete=True,checkpoint=checkpoint.as_posix(),
                                     checkpoint_sha256=sha(checkpoint),env_steps=ppo.env_steps)
                    finally:
                        if hasattr(ppo,'envs'):
                            ppo.envs.close()
                state['arms'][arm] = entry
                atomic_write_json(root/'state.json',state)
            result_dir = Path('results')/root.name
            result_dir.mkdir(parents=True,exist_ok=True)
            submissions = {}
            status(state='exporting')
            for arm,entry in state['arms'].items():
                check_stop(root)
                folder = Path('submissions')/f'{root.name}_{arm}'
                if not folder.exists():
                    command('scripts/export_submission.py',entry['run'],'--out',folder,
                            '--checkpoint','latest','--team',f'e4-{arm}-s{cli.seed}')
                source = json.loads((folder/'weights/source.json').read_text())
                assert source['sha256'] == entry['checkpoint_sha256']
                check = result_dir/f'check_{arm}.json'
                if not check.exists():
                    command('-m','arena.check',folder,'--json',check)
                assert json.loads(check.read_text())['verdict'] == 'PASS'
                submissions[arm] = folder
            if not cli.smoke:
                check_stop(root)
                status(state='arena')
                command('scripts/compare_football_models.py','--baseline',submissions['control'],
                    '--candidate',submissions['features'],'--baseline-label','control','--candidate-label','features',
                    '--reference','submissions/e3_curriculum_seed1_direct','--reference-label','E3_direct',
                    '--seed-start',2026110600+100*cli.seed,'--out',result_dir,'--workers',4,'--stop-file',root/'STOP')
                check_stop(root)
                command('scripts/summarize_model_comparison.py','--results',result_dir,
                        '--baseline-run',state['arms']['control']['run'],'--candidate-run',state['arms']['features']['run'])
            state.update(complete=True,results=result_dir.as_posix())
            atomic_write_json(root/'state.json',state)
            status(state='completed')
        except PauseExperiment:
            (root/'STOP').unlink(missing_ok=True)
            status(state='paused')
        except BaseException as exc:
            status(state='failed',error=repr(exc))
            raise


if __name__ == '__main__':
    main()
