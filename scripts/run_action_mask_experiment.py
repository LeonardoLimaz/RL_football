"""E5: conservative action mask versus frozen E4; same features and PPO budget."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.checkpoint import latest_checkpoint_path
from core.config_loader import load_config
from core.file_io import atomic_write_json
from scripts.run_curriculum_experiment import PhasePPO, PauseExperiment, check_stop, command, experiment_lock, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    cli = parser.parse_args()
    root = cli.root
    root.mkdir(parents=True, exist_ok=True)
    budget = 4096 if cli.smoke else 2097152
    control = json.loads(Path('runs/experiments/e4_observation_seed1/state.json').read_text())['arms']['features']
    assert control['complete'] and sha(control['checkpoint']) == control['checkpoint_sha256']
    code_files = ['core/football_features.py', 'envs/custom_envs/gfootball.py', 'algorithms/ppo.py',
                  'networks/discrete_actor_critic.py', 'scripts/export_submission.py',
                  'scripts/run_action_mask_experiment.py', 'scripts/run_curriculum_experiment.py',
                  'scripts/compare_football_models.py', 'scripts/compare_action_selection.py',
                  'scripts/summarize_model_comparison.py']
    plan = dict(schema_version=1, seed=1, budget=budget, smoke=cli.smoke,
                base_config='configs/ppo_football_shaping.yml',
                config_sha256=sha('configs/ppo_football_shaping.yml'),
                action_mask='conservative_v1', features='enhanced139',
                control=control, control_config_sha256=sha(Path(control['run'])/'config.yml'),
                code_sha256={p: sha(p) for p in code_files},
                initialization='Fresh seed 1; exact same MLP dimensions and initialization as E4; no transfer',
                selection='Fixed final checkpoint; 20 environment seeds, both sides; development panel',
                smoke_note='Smoke only validates integration; E4 control has the full production budget')
    with experiment_lock(root):
        if (root/'plan.json').exists():
            assert json.loads((root/'plan.json').read_text()) == plan, 'Plan/source changed; use a new root'
        else:
            atomic_write_json(root/'plan.json', plan)
        state = json.loads((root/'state.json').read_text()) if (root/'state.json').exists() else dict(arms={'control': control})
        if state.get('complete'):
            print('Already complete'); return
        def status(**fields):
            path = root/'experiment_status.json'
            previous = json.loads(path.read_text()) if path.exists() else {}
            atomic_write_json(path, dict(previous, **fields, updated_at=datetime.now(timezone.utc).isoformat()))
        def stop(signum, frame):
            (root/'STOP').touch()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        try:
            check_stop(root)
            entry = state['arms'].get('masked', {})
            if not entry.get('complete'):
                resume = Path(entry['run']) if entry else None
                args, _ = load_config(str(resume/'config.yml') if resume else plan['base_config'])
                if not resume:
                    args.seed = 1
                    args.exp_name = f'{root.name}_masked'
                    args.total_timesteps = budget
                    args.env_kwargs = dict(args.env_kwargs, features='enhanced139', action_mask='conservative_v1')
                    args.network_kwargs = dict(args.network_kwargs, action_mask=True)
                context = dict(experiment=root.name, arm='masked', phase=1, scenario='5_vs_5',
                               offset=0, arm_budget=budget, phase_budget=budget)
                ppo = PhasePPO(args, resume, root, context)
                try:
                    ppo.initialize()
                    if not resume:
                        ppo._save_progress()
                        entry = dict(run=ppo.run_dir.as_posix())
                        state['arms']['masked'] = entry
                        atomic_write_json(root/'state.json', state)
                    ppo.train()
                    if json.loads((ppo.run_dir/'status.json').read_text())['state'] == 'paused':
                        raise PauseExperiment()
                    assert ppo.global_step == budget
                    checkpoint = latest_checkpoint_path(ppo.run_dir)
                    entry.update(complete=True, checkpoint=checkpoint.as_posix(),
                                 checkpoint_sha256=sha(checkpoint), env_steps=ppo.env_steps)
                finally:
                    if hasattr(ppo, 'envs'):
                        ppo.envs.close()
                state['arms']['masked'] = entry
                atomic_write_json(root/'state.json', state)
            assert sha(entry['checkpoint']) == entry['checkpoint_sha256']
            result_dir = Path('results')/root.name
            result_dir.mkdir(parents=True, exist_ok=True)
            folder = Path('submissions')/f'{root.name}_masked'
            check_stop(root)
            status(state='exporting')
            if not folder.exists():
                staging = folder.with_name(folder.name+'.exporting')
                # Only this runner's exact temporary export; never the final folder.
                if staging.exists():
                    shutil.rmtree(staging)
                command('scripts/export_submission.py', entry['run'], '--out', staging,
                        '--checkpoint', 'latest', '--team', 'e5-conservative-mask-s1')
                staging.rename(folder)
            assert json.loads((folder/'weights/source.json').read_text())['sha256'] == entry['checkpoint_sha256']
            check = result_dir/'check_masked.json'
            if not check.exists():
                command('-m', 'arena.check', folder, '--json', check)
            assert json.loads(check.read_text())['verdict'] == 'PASS'
            check_stop(root)
            if not cli.smoke:
                baseline = Path('submissions/e4_observation_seed1_features')
                assert json.loads((baseline/'weights/source.json').read_text())['sha256'] == control['checkpoint_sha256']
                check_stop(root)
                status(state='arena')
                command('scripts/compare_football_models.py', '--baseline', baseline, '--candidate', folder,
                        '--baseline-label', 'E4', '--candidate-label', 'masked',
                        '--reference', 'submissions/e2_seed1_final', '--reference-label', 'E2',
                        '--seed-start', 2026110900, '--out', result_dir, '--workers', 4, '--stop-file', root/'STOP')
                check_stop(root)
                command('scripts/summarize_model_comparison.py', '--results', result_dir,
                        '--baseline-run', control['run'], '--candidate-run', entry['run'])
            state.update(complete=True, results=result_dir.as_posix())
            atomic_write_json(root/'state.json', state)
            status(state='completed')
        except PauseExperiment:
            (root/'STOP').unlink(missing_ok=True)
            status(state='paused')
        except BaseException as exc:
            status(state='failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
