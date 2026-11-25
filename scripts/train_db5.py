"""E8: fresh shared IPPO, 4 outfield players, native 5v5, DB basic_5 + PopArt.
Frente B: same trainer with a centralized MAPPO critic (``critic: mappo``).

python -m scripts.train_db5 --run runs/e8_db5_seed83
python -m scripts.train_db5 --config configs/frente_b/mappo.yml --run runs/frente_b/mappo_seed1
Touch RUN/STOP to pause after an update; remove it and repeat command to resume.
Only the critic and its value inputs differ between ``ippo`` and ``mappo``.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import random
import signal
import time
import traceback
import numpy as np
import torch
import yaml
from core.checkpoint import save_checkpoint, latest_checkpoint_path, load_checkpoint, apply_rng_state, gather_rng_state
from core.file_io import atomic_write_json
from networks.db5_ippo import DB5Policy, gae
from networks.db5_mappo import DB5MAPPOPolicy
from scripts.db5_runtime import worker, export_policy, evaluate_match, validate_export, sha


class PauseRequested(Exception):
    pass


@contextmanager
def lock_run(run):
    import fcntl  # Football training runs in the Linux Docker image.
    with (run / '.lock').open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def receive(pipe):
    if not pipe.poll(120):
        raise TimeoutError('Football worker did not reply within 120 seconds')
    value = pipe.recv()
    if isinstance(value, dict) and 'error' in value:
        raise RuntimeError(value['error'])
    return value


def opponent_pool(snapshots, reference):
    if not snapshots:
        return [('builtin', 0.75), (reference, 0.25)]
    recent = snapshots[-4:]
    return [('builtin', 0.5), (reference, 0.25)] + [(s, 0.25 / len(recent)) for s in recent]


def update(model, optimizer, obs, actions, old_logp, advantages, returns, cfg, critic_inputs=None,
           cover_labels=None):
    """Tensors are [time, env, player, ...]. ``critic_inputs`` defaults to the local
    observations (IPPO); MAPPO passes the global state replicated per player."""
    critic_inputs = obs if critic_inputs is None else critic_inputs
    for name, tensor in (('actions', actions), ('old_logp', old_logp), ('advantages', advantages),
                         ('returns', returns), ('critic_inputs', critic_inputs)):
        if tensor.shape[:3] != obs.shape[:3]:
            raise ValueError(f'{name} leading axes {tuple(tensor.shape[:3])} != obs {tuple(obs.shape[:3])}')
    flat = lambda x: x.reshape((-1,) + x.shape[3:])
    obs, actions, old_logp, critic_inputs = flat(obs), flat(actions), flat(old_logp), flat(critic_inputs)
    if cover_labels is not None:
        cover_labels = cover_labels.flatten().long()
        allowed = obs.gather(1, cover_labels.clamp_min(0)[:, None]).squeeze(1) > .5
        cover_labels = cover_labels.masked_fill(~allowed, -1)
    adv, targets = advantages.flatten(), returns.flatten()
    with torch.no_grad():
        # returns - values == advantages, so this is the usual explained variance.
        explained = (1 - adv.var(unbiased=False) / targets.var(unbiased=False).clamp(min=1e-8)).item()
        advantage_std = adv.std(unbiased=False).item()
    model.update_popart(targets, optimizer)
    targets = (targets - model.value_mean) / model.value_std
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    metrics = []
    stop = False
    for _ in range(cfg['epochs']):
        indices = torch.randperm(len(obs), device=obs.device)
        for ids in indices.split(cfg['minibatch']):
            dist = torch.distributions.Categorical(logits=model(obs[ids]))
            log_ratio = dist.log_prob(actions[ids]) - old_logp[ids]
            ratio = log_ratio.exp()
            policy_loss = torch.maximum(-adv[ids] * ratio,
                -adv[ids] * ratio.clamp(1 - cfg['clip'], 1 + cfg['clip'])).mean()
            value_loss = 0.5 * (model.normalized_value(critic_inputs[ids]) - targets[ids]).square().mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + cfg['value_coef'] * value_loss - cfg['entropy_coef'] * entropy
            if cover_labels is not None:
                labels = cover_labels[ids]
                valid = labels >= 0
                auxiliary = -dist.log_prob(labels.clamp_min(0))
                loss = loss + cfg['cover_coef'] * (auxiliary * valid).sum() / valid.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite PPO loss; last valid checkpoint preserved')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean().item()
                metrics.append([value_loss.item(), entropy.item(), kl,
                                ((ratio - 1).abs() > cfg['clip']).float().mean().item()])
            if kl > cfg['target_kl']:
                stop = True
                break
        if stop:
            break
    result = dict(zip(('losses/value_loss', 'losses/entropy', 'losses/approx_kl', 'losses/clipfrac'),
                      np.mean(metrics, axis=0).tolist()))
    result.update({'losses/explained_variance': explained, 'db5/advantage_std': advantage_std})
    if cover_labels is not None:
        result['defense/labeled_player_steps'] = int((cover_labels >= 0).sum().item())
    return result


def build_model(cfg):
    if cfg['critic'] == 'mappo':
        return DB5MAPPOPolicy(goalkeeper=cfg['critic_goalkeeper'])
    if cfg['critic'] == 'ippo':
        return DB5Policy()
    raise ValueError(f"Unknown critic {cfg['critic']!r}")


def gate(run, candidate, previous, cfg, step, status, final=False):
    if 'fixed_pool' in cfg:
        from scripts.integration_abc import assess
        return assess(run, candidate, cfg, step, status, final, PauseRequested)
    out = run / 'evaluations' / (f'final_gs{step}' if final else f'gs{step}')
    out.mkdir(parents=True, exist_ok=True)
    targets = ['builtin', 'random', cfg['reference']]
    if final:
        targets.append('submissions/e2_seed1_final')
    if previous and previous != candidate:
        targets.append(previous)
    tasks = [(candidate, opponent, (1983000 if final else 983000) + i, side)
             for opponent in targets for i in range(cfg['final_eval_seeds'] if final else cfg['eval_seeds']) for side in ('left', 'right')]
    records = []
    pending = []
    for index, task in enumerate(tasks):
        file = out / f'match_{index:03d}.json'
        if file.exists():
            records.append(json.loads(file.read_text()))
        else:
            pending.append((file, task))
    with ProcessPoolExecutor(max_workers=cfg['workers'], mp_context=mp.get_context('spawn')) as pool:
        futures = {pool.submit(evaluate_match, task): file for file, task in pending}
        for future in as_completed(futures):
            record = future.result()
            atomic_write_json(futures[future], record)
            records.append(record)
            status('evaluating', evaluation_done=len(records), evaluation_total=len(tasks))
            if (run / 'STOP').exists():
                for pending_future in futures:
                    pending_future.cancel()
                raise PauseRequested()
    summary = {}
    for opponent in targets:
        games = [r for r in records if r['opponent'] == opponent]
        summary[opponent] = dict(games=len(games), wins=sum(r['goals_for'] > r['goals_against'] for r in games),
            draws=sum(r['goals_for'] == r['goals_against'] for r in games),
            goals_for=sum(r['goals_for'] for r in games), goals_against=sum(r['goals_against'] for r in games))
    atomic_write_json(out / 'summary.json', summary)
    return summary


def train(args):
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    mappo = args.critic == 'mappo'
    cfg = dict(algorithm='shared-MAPPO-DB5-v1' if mappo else 'shared-IPPO-DB5-v1',
        critic=args.critic, critic_goalkeeper=bool(args.critic_goalkeeper),
        critic_state=('single centralized V(s_t); state = raw concat of basic_5 physical features, '
                      + ('4 outfield + AI keeper (5x114)' if args.critic_goalkeeper else '4 outfield (4x114)')
                      + '; single PopArt; training only, never exported') if mappo
                     else 'local V per player from own 114 features',
        seed=args.seed, workers=args.workers,
        total_timesteps=args.steps, rollout=args.rollout, checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every, eval_seeds=args.eval_seeds, final_eval_seeds=args.final_eval_seeds, device=args.device,
        gamma=0.9995, gae_lambda=0.95, learning_rate=0.0005, epochs=5, minibatch=1024,
        clip=0.2, entropy_coef=0.01, value_coef=1.0, max_grad_norm=0.5, target_kl=0.03,
        reference='submissions/e6_credit_seed1_credit', reward='5 * scoring; shared team reward',
        players=4, scenario='5_vs_5', feature_normalization='LayerNorm114', popart_beta=0.99999,
        time_limit='finite-horizon terminal; no cross-match bootstrap',
        resume='restore optimizer, network, PopArt, RNGs and counters; restart partial engine matches',
        upstream='a89b2c230e68e37752be6bb912c39d87796039da')
    files = ['scripts/train_db5.py', 'scripts/db5_runtime.py', 'networks/db5_ippo.py',
             'networks/db5_mappo.py', 'core/db5_encoder.py', 'core/checkpoint.py', 'envs/custom_envs/gfootball.py']
    bc = getattr(args, 'abc_bc', None)
    if bc:
        from scripts.integration_abc import fixed_pool, initialize_actor
        pool = fixed_pool()
        cfg.update(fixed_pool=dict(pool), reference=pool[-1][0], bc_checkpoint=str(bc),
                   bc_sha256=sha(bc), actor_lr=0.00005, critic_warmup=40, entropy_coef=0.001)
        files.extend(['scripts/integration_abc.py', 'scripts/evaluate_population.py',
                      'scripts/db5_attack_runtime.py', 'scripts/db5_export_io.py'])
    study = getattr(args, 'opponent_study', None)
    if study:
        from scripts.run_opponent_study import prepare_arm
        pool = prepare_arm(cfg, study)
        files.append('scripts/run_opponent_study.py')
    guidance = getattr(args, 'defensive_guidance', False)
    if guidance:
        cfg['cover_coef'] = .05
        files.extend(['scripts/defensive_cover.py', 'scripts/scripted_e10.py'])
    cfg['source_sha256'] = {f: sha(f) for f in files}
    cfg['reference_sha256'] = {p.name: sha(p) for p in Path(cfg['reference']).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    if guidance:
        from scripts.run_cover_study import verify_control
        verify_control(cfg)
    config_path = run / 'config.yml'
    if config_path.exists():
        if yaml.safe_load(config_path.read_text()) != cfg:
            raise ValueError('Run configuration/source changed: use a new run directory')
    else:
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    if (run / 'STOP').exists():
        print('STOP exists; remove it explicitly to resume.', flush=True)
        return
    if (run / 'status.json').exists() and json.loads((run / 'status.json').read_text()).get('state') == 'completed':
        print('Run already completed; results preserved.', flush=True)
        return
    torch.set_num_threads(1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device(args.device)
    model = build_model(cfg).to(device)
    parameters = model.parameters()
    if bc:
        initialize_actor(model, bc)
        parameters = [dict(params=model.actor.parameters(), lr=cfg['actor_lr']),
                      dict(params=model.critic.parameters())]
    optimizer = torch.optim.Adam(parameters, lr=cfg['learning_rate'], eps=1e-5)
    if study:
        parent = load_checkpoint(Path(cfg['parent_checkpoint']))['algorithm']
        model.load_state_dict(parent['model'])
        optimizer.load_state_dict(parent['optimizer'])
    step = updates = 0
    snapshots = []
    best = None
    best_score = None
    best_conceded = None
    bad_gates = 0
    next_eval = 0
    last_save = 0
    saved_workers = [None] * args.workers
    recent = deque(maxlen=100)
    elapsed_before = 0.0
    checkpoint = latest_checkpoint_path(run)
    if checkpoint:
        saved = load_checkpoint(checkpoint)
        state = saved['algorithm']
        if state['config'] != cfg:
            raise ValueError('Checkpoint/config mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        apply_rng_state(saved['rng'], cuda=device.type == 'cuda')
        step = saved['global_step']; updates = state['updates']; snapshots = state['snapshots']
        best = state['best']; best_score = state['best_score']; best_conceded = state['best_conceded']
        bad_gates = state['bad_gates']; next_eval = state['next_eval']
        saved_workers = state['workers']; recent.extend(state['recent']); elapsed_before = state['elapsed']
        last_save = step
        # Remove only uncommitted log tails from this run, not historical runs.
        for filename in ('metrics.jsonl', 'episodes.jsonl'):
            path = run / filename
            if path.exists():
                committed = []
                for line in path.read_text().splitlines():
                    try:
                        if json.loads(line)['global_step'] <= step:
                            committed.append(line)
                    except (ValueError, KeyError):
                        pass
                path.write_text('\n'.join(committed) + ('\n' if committed else ''))
    started = time.monotonic()
    def status(value, **extra):
        atomic_write_json(run / 'status.json', dict(state=value, global_step=step, env_steps=step,
            agent_samples=step * 4, total_timesteps=args.steps, updates=updates,
            latest_checkpoint=str(checkpoint), best_submission=best,
            updated_at=datetime.now(timezone.utc).isoformat(), **extra))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: (run / 'STOP').touch())
    ctx = mp.get_context('spawn')
    pipes, processes = [], []
    try:
        for i in range(args.workers):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, daemon=True,
                                  args=(child, args.seed + i * 1000, saved_workers[i], cfg['critic_goalkeeper']),
                                  kwargs={'defensive_guidance': True} if guidance else {})
            process.start(); child.close()
            pipes.append(parent); processes.append(process)
        pool_spec = pool if bc else opponent_pool(snapshots, cfg['reference'])
        for pipe in pipes:
            pipe.send(('init', pool_spec))
        features = np.stack([receive(p) for p in pipes])
        rollout_model = deepcopy(model).cpu().eval()

        def save(permanent=False):
            nonlocal checkpoint, last_save
            for pipe in pipes:
                pipe.send(('state', None))
            states = [receive(p) for p in pipes]
            checkpoint = save_checkpoint(run, step, dict(config=cfg, model=model.state_dict(),
                optimizer=optimizer.state_dict(), updates=updates, snapshots=snapshots,
                best=best, best_score=best_score, best_conceded=best_conceded, bad_gates=bad_gates,
                next_eval=next_eval, workers=states, recent=list(recent),
                elapsed=elapsed_before + time.monotonic() - started), checkpoints_to_keep=5)
            if permanent:
                import shutil
                destination = run / 'milestones' / checkpoint.name
                destination.parent.mkdir(exist_ok=True)
                # A milestone is never overwritten with later state at the same step.
                if not destination.exists():
                    shutil.copyfile(checkpoint, destination)
            last_save = step

        status('running')
        while True:
            if (run / 'STOP').exists() or (args.pause_after_updates and updates >= args.pause_after_updates):
                save(); status('paused'); return
            if step >= next_eval or step >= args.steps:
                status('evaluating')
                save(permanent=True)
                folder = run / 'snapshots' / f'gs{step}'
                if bc:
                    from scripts.db5_export_io import export_policy as publish_policy
                    publish_policy(deepcopy(model).export_module(), folder, run / 'milestones' / checkpoint.name)
                elif not folder.exists():
                    # MAPPO: actor only; the centralized critic never leaves training.
                    export_policy(deepcopy(model).export_module(), folder, run / 'milestones' / checkpoint.name)
                probe = folder / 'check_probe.json'
                if not probe.exists() or json.loads(probe.read_text())['verdict'] != 'PASS':
                    rng_state = gather_rng_state()
                    validate_export(deepcopy(model), folder)
                    apply_rng_state(rng_state, cuda=device.type == 'cuda')
                summary = gate(run, str(folder), best, cfg, step, status)
                builtin = summary['builtin']
                score = (builtin['wins'], builtin['goals_for'] - builtin['goals_against'])
                if bc:
                    score = (sum(row['score'] for row in summary.values()),
                             sum(row['goal_diff'] for row in summary.values()))
                conceded = builtin['goals_against'] / builtin['games']
                severe = best_conceded is not None and conceded >= 20 and conceded >= best_conceded + 10
                bad_gates = bad_gates + 1 if severe else 0
                if best_score is None or tuple(score) > tuple(best_score):
                    best, best_score, best_conceded = str(folder), score, conceded
                    atomic_write_json(run / 'best.json', dict(submission=best, global_step=step,
                        summary=summary, provisional=True, selection=('fixed panel score then goal difference' if bc
                            else 'builtin wins then goal difference; small validation set')))
                if not bc and step > 0 and not severe and str(folder) not in snapshots:
                    snapshots.append(str(folder))
                next_eval = (step // args.eval_every + 1) * args.eval_every
                for pipe in pipes:
                    pipe.send(('pool', pool if bc else opponent_pool(snapshots, cfg['reference'])))
                for pipe in pipes:
                    receive(pipe)
                save()
                if bad_gates >= 2:
                    (run / 'STOP').write_text('Two consecutive severe 5v5 regressions. Review before resuming.')
                    status('paused', reason='severe_regression'); return
                if step >= args.steps:
                    # Independent held-out seeds; choose only on the earlier validation bank.
                    gate(run, best, str(folder) if best != str(folder) else None, cfg, step, status, final=True)
                    from arena.check import run_check
                    from dataclasses import asdict
                    report = run_check(best)
                    atomic_write_json(run / 'final_check.json', dict(verdict='PASS' if report.passed else 'FAIL',
                        findings=[asdict(f) for f in report.findings], matches=report.matches))
                    if not report.passed:
                        raise RuntimeError('Selected submission failed final arena.check')
                    status('completed'); return
                status('running')
            start_update = time.monotonic()
            rollout_model.load_state_dict(model.state_dict())
            observations, actions, logps, rewards, values, dones = [], [], [], [], [], []
            labels = []
            # Count actual engine transitions, not the four player samples.
            length = min(args.rollout, max(1, (args.steps - step + args.workers - 1) // args.workers))
            for _ in range(length):
                # features: [env, rows, 133]; rows 0..3 act, optional row 4 is critic-only.
                tensor = torch.from_numpy(features)
                with torch.inference_mode():
                    dist = torch.distributions.Categorical(logits=rollout_model(tensor[:, :4]))
                    action = dist.sample()
                    value = rollout_model.value(rollout_model.critic_input(tensor))
                    logp = dist.log_prob(action)
                observations.append(features.copy()); actions.append(action.numpy())
                values.append(value.numpy()); logps.append(logp.numpy())
                for pipe, a in zip(pipes, action.tolist()):
                    pipe.send(('step', a))
                replies = [receive(p) for p in pipes]
                if guidance:
                    labels.append([r[4] for r in replies])
                features = np.stack([r[0] for r in replies])
                rewards.append([r[1] for r in replies]); dones.append([r[2] for r in replies])
                step += args.workers
                for reply in replies:
                    record = reply[3]
                    if record:
                        record['global_step'] = step
                        recent.append(record)
                        with (run / 'episodes.jsonl').open('a') as stream:
                            stream.write(json.dumps(record) + '\n')
            to_tensor = lambda x: torch.as_tensor(np.asarray(x), device=device)
            with torch.inference_mode():
                next_value = model.value(model.critic_input(to_tensor(features)))
                # Shared team reward [T, E]; values [T, E, 4] (MAPPO: one V copied per player).
                advantages, returns = gae(to_tensor(rewards).float(), to_tensor(values), next_value,
                    to_tensor(dones).float(), cfg['gamma'], cfg['gae_lambda'])
            rollout = to_tensor(observations)
            if bc:
                model.actor.requires_grad_(updates >= cfg['critic_warmup'])
            metrics = update(model, optimizer, rollout[:, :, :4], to_tensor(actions),
                             to_tensor(logps), advantages, returns, cfg, model.critic_input(rollout),
                             to_tensor(labels) if guidance else None)
            updates += 1
            metrics.update(global_step=step, **{'charts/SPS': length * args.workers / (time.monotonic() - start_update),
                'db5/agent_samples': step * 4, 'db5/popart_std': model.value_std.item(),
                'db5/popart_mean': model.value_mean.item(), 'db5/pool_size': len(pool) if bc else len(snapshots)})
            if recent:
                scores = [r['score'][0] - r['score'][1] for r in recent]
                metrics.update({'football/scoring_mean_last100': float(np.mean(scores)),
                    'charts/episodic_return_mean_last100': float(np.mean(scores) * 5),
                    'db5/goals_for_last100': float(np.mean([r['score'][0] for r in recent])),
                    'db5/goals_against_last100': float(np.mean([r['score'][1] for r in recent])),
                    'db5/owned_pass_requests_last100': float(np.mean([r['owned_pass_requests'] for r in recent])),
                    'db5/owned_shot_requests_last100': float(np.mean([r['owned_shot_requests'] for r in recent])),
                    'db5/advanced_possession_fraction': sum(r['advanced_possession'] for r in recent) / max(1, sum(r['own_possession'] for r in recent))})
            with (run / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics, allow_nan=False) + '\n')
            if step - last_save >= args.checkpoint_every:
                save()
            status('running')
            print(json.dumps(dict(step=step, sps=round(metrics['charts/SPS'], 1), updates=updates,
                                  elapsed_s=round(elapsed_before + time.monotonic() - started))), flush=True)
    except PauseRequested:
        status('paused', reason='STOP during evaluation; completed games cached')
    except BaseException:
        status('failed', error=traceback.format_exc())
        raise
    finally:
        for pipe, process in zip(pipes, processes):
            if process.is_alive():
                try:
                    pipe.send(('close', None))
                except (BrokenPipeError, EOFError):
                    pass
            process.join(timeout=3)
            if process.is_alive():
                process.terminate(); process.join(timeout=3)
            pipe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='YAML with argument defaults (underscore names); CLI wins')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--abc-bc', help='Start from the E10 BC actor and train on the frozen C0 pool')
    parser.add_argument('--defensive-guidance', action='store_true',
                        help='Add a training-only post-turnover movement loss to the mixed continuation')
    parser.add_argument('--opponent-study', choices=['control', 'mixed'],
                        help='Continue the selected ABC MAPPO with its full training state and a paired fresh seed')
    parser.add_argument('--critic', choices=['ippo', 'mappo'], default='ippo',
                        help='ippo = E8 local critic; mappo = centralized critic (Frente B)')
    parser.add_argument('--critic-goalkeeper', action=argparse.BooleanOptionalAction, default=None,
                        help='MAPPO only: add the AI keeper to the critic state (default: on for mappo)')
    parser.add_argument('--seed', type=int, default=83)
    parser.add_argument('--steps', type=int, default=5242880)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--rollout', type=int, default=256)
    parser.add_argument('--eval-every', type=int, default=524288)
    parser.add_argument('--eval-seeds', type=int, default=2)
    parser.add_argument('--final-eval-seeds', type=int, default=20)
    parser.add_argument('--checkpoint-every', type=int, default=16384)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--pause-after-updates', type=int, default=0,
                        help='Operational pause for resume checks; does not change training configuration')
    preliminary, _ = parser.parse_known_args()
    if preliminary.config:
        values = yaml.safe_load(preliminary.config.read_text(encoding='utf-8')) or {}
        known = {action.dest for action in parser._actions}
        unknown = sorted(set(values) - known - {'config'})
        if unknown:
            parser.error(f'unknown keys in {preliminary.config}: {unknown}')
        if 'run' in values:
            values['run'] = Path(values['run'])
        parser.set_defaults(**values)
    args = parser.parse_args()
    if args.defensive_guidance and args.opponent_study != 'mixed':
        parser.error('--defensive-guidance requires --opponent-study mixed')
    if args.opponent_study and (not args.abc_bc or args.critic != 'mappo'):
        parser.error('--opponent-study requires --abc-bc and --critic mappo')
    if args.run is None:
        parser.error('--run is required (CLI or YAML)')
    if args.critic_goalkeeper is None:
        args.critic_goalkeeper = args.critic == 'mappo'
    if args.critic_goalkeeper and args.critic != 'mappo':
        parser.error('--critic-goalkeeper requires --critic mappo (the IPPO critic is local)')
    for key in ('steps', 'workers', 'rollout', 'eval_every', 'eval_seeds', 'final_eval_seeds', 'checkpoint_every'):
        if getattr(args, key) < 1:
            parser.error(f'{key} must be positive')
    args.run.mkdir(parents=True, exist_ok=True)
    with lock_run(args.run):
        train(args)


if __name__ == '__main__':
    main()
