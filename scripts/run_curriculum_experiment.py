"""E3: matched continuation from E2, resumable across three training phases.

Run inside the football image. A root STOP file pauses the entire experiment.
Rerunning the identical command resumes; it never reinitializes a saved phase.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym
import torch

from algorithms.ppo import PPO
from core.checkpoint import latest_checkpoint_path, load_checkpoint
from core.config_loader import load_config
from core.file_io import atomic_write_json as write_json, replace_with_retry

SOURCE = Path('runs/ppo_football_shaping/GFootball-5_vs_5-v0__fcaacbd5b02534fd__1__20261024_192021/checkpoint_gs2097152.pt')
SCENARIOS = ['academy_empty_goal_close', 'academy_run_to_score_with_keeper', '5_vs_5']
BUDGETS = [262144, 524288, 1310720]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def experiment_lock(root):
    # OS locks release on crashes; an old lock file does not block resumption.
    with (root / '.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.write(b'0'); stream.flush(); stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def transfer_training_state(ppo, source):
    """Carry actor, critic and Adam, but not source counters or RNG streams."""
    bundle = load_checkpoint(source)
    state = bundle['algorithm']
    ppo.agent.load_state_dict(state['agent_state_dict'], strict=True)
    ppo.optimizer.load_state_dict(state['optimizer_state_dict'])
    # The shared schedule sets the actual LR at the first update of each phase.
    write_json(ppo.run_dir / 'initialization.json', {
        'source': str(source), 'sha256': sha(source), 'source_global_step': bundle['global_step'],
        'copied': ['actor', 'critic', 'Adam'], 'counters': 'new phase',
        'rng': 'fresh phase seed; restored normally on resume',
    })


class PhasePPO(PPO):
    def __init__(self, args, resume, root, context):
        super().__init__(args, resume)
        self.experiment_root, self.context = root, context

    def _write_status(self, state):
        super()._write_status(state)
        data = dict(self.context, state=state, active_run=self.run_dir.as_posix(),
                    phase_step=self.global_step,
                    arm_steps=self.context['offset'] + self.global_step,
                    updated_at=datetime.now(timezone.utc).isoformat())
        write_json(self.experiment_root / 'experiment_status.json', data)
        if (self.experiment_root / 'STOP').exists():
            self.stop_requested = True

    def _post_training_eval(self):
        # Explicit seeded, scoring-only evaluation is performed by the runner.
        path = self.run_dir / 'model.pt'
        temp = path.with_suffix('.pt.tmp')
        torch.save(self.agent.state_dict(), temp)
        replace_with_retry(temp, path)


class PauseExperiment(Exception):
    pass


def check_stop(root):
    if (root / 'STOP').exists():
        raise PauseExperiment()


def evaluate_phase(model, args, run_dir, root, phase, episodes):
    """Persist every diagnostic episode; no evaluation transitions train PPO."""
    target = run_dir / 'phase_evaluation.json'
    checkpoint = latest_checkpoint_path(run_dir)
    signature = dict(checkpoint_sha256=sha(checkpoint), scenario=args.env_id,
                     seed_start=2026102700 + 100 * phase, episodes=episodes,
                     rewards='scoring', deterministic=True)
    saved = json.loads(target.read_text()) if target.exists() else dict(signature=signature, episodes=[])
    assert saved['signature'] == signature
    kwargs = dict(args.env_kwargs, rewards='scoring')
    env = gym.make(args.env_id, **kwargs)
    model = model.to('cpu').eval()
    try:
        for index in range(len(saved['episodes']), episodes):
            check_stop(root)
            obs, _ = env.reset(seed=signature['seed_start'] + index)
            score, steps, shots, passes, shots_ball, passes_ball = 0., 0, 0, 0, 0, 0
            done = False
            while not done:
                raw = env.unwrapped.raw_observations()[0]
                has_ball = raw['ball_owned_team'] == 0 and raw['ball_owned_player'] == raw['active']
                with torch.no_grad():
                    action = int(model.act(torch.as_tensor(obs, dtype=torch.float32)[None], deterministic=True)[0])
                shots += int(action == 12); passes += int(action in (9, 10, 11))
                shots_ball += int(action == 12 and has_ball)
                passes_ball += int(action in (9, 10, 11) and has_ball)
                obs, reward, terminated, truncated, _ = env.step(action)
                score += float(reward); steps += 1
                done = terminated or truncated
                if steps > 3001:
                    raise RuntimeError('Unexpected scenario horizon')
            saved['episodes'].append(dict(seed=signature['seed_start'] + index, score=score,
                steps=steps, shot_requests=shots, pass_requests=passes,
                shot_with_ball=shots_ball, pass_with_ball=passes_ball))
            write_json(target, saved)
    finally:
        env.close()
    return dict(episodes=episodes,
                positive_score_rate=sum(r['score'] > 0 for r in saved['episodes']) / episodes,
                mean_score=sum(r['score'] for r in saved['episodes']) / episodes,
                shot_with_ball=sum(r['shot_with_ball'] for r in saved['episodes']),
                pass_with_ball=sum(r['pass_with_ball'] for r in saved['episodes']))


def run_training(root, plan, state):
    for arm in ('curriculum', 'direct'):
        source = Path(plan['source'])
        offset = 0
        for phase, budget in enumerate(plan['budgets']):
            check_stop(root)
            key = f'{arm}_{phase + 1}'
            entry = state['phases'].get(key, {})
            if entry.get('complete'):
                source = Path(entry['checkpoint'])
                assert sha(source) == entry['checkpoint_sha256']
                offset += budget
                continue
            scenario = SCENARIOS[phase] if arm == 'curriculum' else '5_vs_5'
            resume = Path(entry['run']) if entry else None
            if resume:
                args, _ = load_config(str(resume / 'config.yml'))
            else:
                args, _ = load_config(plan['base_config'])
                args.exp_name = f"{root.name}_{key}"
                args.env_id = f'GFootball/{scenario}-v0'
                args.seed = 1 + phase * 100
                args.total_timesteps = budget
                args.ppo.lr_schedule_steps = sum(plan['budgets'])
                args.ppo.lr_schedule_offset = offset
            context = dict(experiment=root.name, arm=arm, phase=phase + 1, scenario=scenario,
                           offset=offset, arm_budget=sum(plan['budgets']), phase_budget=budget)
            ppo = PhasePPO(args, resume, root, context)
            try:
                ppo.initialize()
                if not resume:
                    transfer_training_state(ppo, source)
                    ppo._save_progress()  # valid step-zero recovery point with transferred weights
                    entry = dict(run=ppo.run_dir.as_posix(), source=str(source), source_sha256=sha(source))
                    state['phases'][key] = entry
                    write_json(root / 'state.json', state)
                ppo.train()
            finally:
                if hasattr(ppo, 'envs'):
                    ppo.envs.close()
            status = json.loads((ppo.run_dir / 'status.json').read_text())
            if status['state'] == 'paused':
                raise PauseExperiment()
            assert ppo.global_step == budget
            # Recover an interrupted post-training model save before evaluation.
            if not (ppo.run_dir / 'model.pt').exists():
                ppo._post_training_eval()
            ppo._write_status('evaluating')
            diagnostic = evaluate_phase(ppo.agent, args, ppo.run_dir, root, phase, plan['eval_episodes'])
            source = latest_checkpoint_path(ppo.run_dir)
            entry.update(complete=True, checkpoint=source.as_posix(), checkpoint_sha256=sha(source),
                         env_steps=ppo.env_steps, diagnostic=diagnostic,
                         transition_reason='fixed preregistered phase budget reached')
            write_json(root / 'state.json', state)
            ppo._write_status('completed')
            print(f'PHASE COMPLETE {key}: {json.dumps(entry)}', flush=True)
            offset += budget


def command(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def run_arena(root, state, plan):
    submissions = {}
    results = Path('results') / root.name
    results.mkdir(parents=True, exist_ok=True)
    for arm in ('direct', 'curriculum'):
        check_stop(root)
        run = Path(state['phases'][f'{arm}_3']['run'])
        folder = Path('submissions') / f'{root.name}_{arm}'
        if not folder.exists():
            command('scripts/export_submission.py', run, '--out', folder,
                    '--checkpoint', 'latest', '--team', f'e3-{arm}-seed1')
        source = json.loads((folder / 'weights/source.json').read_text())
        assert source['sha256'] == state['phases'][f'{arm}_3']['checkpoint_sha256']
        check = results / f'check_{arm}.json'
        if not check.exists():
            command('-m', 'arena.check', folder, '--json', check)
        assert json.loads(check.read_text())['verdict'] == 'PASS'
        submissions[arm] = folder
    check_stop(root)
    command('scripts/compare_football_models.py', '--baseline', submissions['direct'],
            '--candidate', submissions['curriculum'], '--baseline-label', 'direct',
            '--candidate-label', 'curriculum', '--reference', 'submissions/e2_seed1_final',
            '--reference-label', 'E2', '--seed-start', 2026103000, '--out', results, '--workers', 4,
            '--stop-file', root / 'STOP')
    check_stop(root)
    command('scripts/summarize_model_comparison.py', '--results', results,
            '--baseline-run', state['phases']['direct_3']['run'],
            '--candidate-run', state['phases']['curriculum_3']['run'])
    state['arena_results'] = results.as_posix()
    write_json(root / 'state.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--smoke', action='store_true')
    cli = parser.parse_args()
    root = cli.root
    root.mkdir(parents=True, exist_ok=True)
    base = Path('configs/ppo_football_shaping.yml')
    plan = dict(version=1, source=cli.source.as_posix(), source_sha256=sha(cli.source),
                base_config=base.as_posix(), base_config_sha256=sha(base),
                budgets=[4096] * 3 if cli.smoke else BUDGETS,
                scenarios=SCENARIOS, eval_episodes=2 if cli.smoke else 20,
                phase_seeds=[1, 101, 201], smoke=cli.smoke,
                optimizer='carry Adam and both networks; restart one shared LR schedule for both arms',
                transitions='fixed phase budgets; diagnostic evaluations do not select checkpoints')
    with experiment_lock(root):
        if (root / 'plan.json').exists():
            assert json.loads((root / 'plan.json').read_text()) == plan, 'Plan/source changed; use a new root'
        else:
            write_json(root / 'plan.json', plan)
        state = json.loads((root / 'state.json').read_text()) if (root / 'state.json').exists() else {'phases': {}}
        if state.get('complete'):
            print('Experiment already completed.'); return
        def stop(signum, frame):
            (root / 'STOP').touch()
            print('Pause requested; completing current update or evaluation episode.', flush=True)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        try:
            run_training(root, plan, state)
            if not cli.smoke:
                status = json.loads((root / 'experiment_status.json').read_text())
                write_json(root / 'experiment_status.json', dict(status, state='arena'))
                run_arena(root, state, plan)
            state['complete'] = True
            write_json(root / 'state.json', state)
            final_state = 'completed'
        except PauseExperiment:
            (root / 'STOP').unlink(missing_ok=True)
            final_state = 'paused'
        except BaseException as exc:
            status = json.loads((root / 'experiment_status.json').read_text()) if (root / 'experiment_status.json').exists() else {}
            write_json(root / 'experiment_status.json', dict(status, state='failed', error=repr(exc)))
            raise
        status = json.loads((root / 'experiment_status.json').read_text()) if (root / 'experiment_status.json').exists() else {}
        write_json(root / 'experiment_status.json', dict(status, state=final_state,
                   updated_at=datetime.now(timezone.utc).isoformat()))
        print(f'Experiment {final_state}: {root}', flush=True)


if __name__ == '__main__':
    main()
