"""Train a fixed-population segment of shared IPPO. Runs inside GRF Docker."""
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
import yaml

from core.checkpoint import (apply_rng_state, latest_checkpoint_path, load_checkpoint,
                             save_checkpoint)
from core.file_io import atomic_write_json
from networks.db5_ippo import DB5Policy, gae
from scripts.db5_export_io import export_policy
from scripts.db5_runtime import worker, sha, validate_export
from scripts.train_db5 import receive, update

PPO = dict(epochs=5, minibatch=1024, clip=.2, value_coef=.5, entropy_coef=.01,
           max_grad_norm=.5, target_kl=.03)
# Match the historical shared-IPPO value coefficient.
PPO['value_coef'] = 1.0


class Paused(Exception):
    pass


def log_row(path, row):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


def trim_uncommitted(path, step):
    if not path.exists():
        return
    kept = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            if json.loads(line)['global_step'] <= step:
                kept.append(line)
        except (KeyError, ValueError):
            continue
    from core.file_io import replace_with_retry
    tmp = path.with_suffix('.recovering')
    tmp.write_text(''.join(line + '\n' for line in kept), encoding='utf-8')
    replace_with_retry(tmp, path)


def train_segment(run, spec, source, pool, stop, device, pause_at=None):
    """At round boundaries partial matches restart in every arm. Resume a saved segment."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    budget, workers, rollout = (spec[k] for k in ('steps', 'workers', 'rollout'))
    if not all(isinstance(n, int) and n > 0 for n in (budget, workers, rollout)) or budget % workers:
        raise ValueError('Steps must be positive and divisible by workers')
    cfg = dict(**spec, total_timesteps=budget, source_sha256=sha(source) if source else None,
               pool=pool, device=device, ppo=PPO, gamma=.9995, gae_lambda=.95, lr=.0005)
    cfg = json.loads(json.dumps(cfg))
    manifest = run/'config.yml'
    if manifest.exists() and yaml.safe_load(manifest.read_text()) != cfg:
        raise ValueError(f'Configuration differs in {run}')
    if not manifest.exists():
        manifest.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    seed = cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = DB5Policy().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], eps=1e-5)
    latest = latest_checkpoint_path(run)
    if latest or source:
        saved = load_checkpoint(latest or source)
        state = saved['algorithm']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
    step, workers_state, elapsed = 0, [None]*workers, 0.
    if latest:
        if state['config'] != cfg:
            raise ValueError('Checkpoint identity mismatch')
        step = saved['global_step']
        workers_state = state['workers']
        elapsed = state['seconds']
        apply_rng_state(saved['rng'], cuda=device == 'cuda')
        for name in ('metrics.jsonl', 'episodes.jsonl'):
            trim_uncommitted(run/name, step)
    started = time.monotonic()

    def status(state_name, **details):
        from datetime import datetime, timezone
        atomic_write_json(run/'status.json', dict(state=state_name, global_step=step,
            total_timesteps=budget, latest_checkpoint=str(latest), updated_at=datetime.now(timezone.utc).isoformat(), **details))

    if (run/'done.json').exists():
        receipt = json.loads((run/'done.json').read_text())
        if step != budget or sha(latest) != receipt['checkpoint_sha256']:
            raise ValueError(f'Damaged completed segment: {run}')
        return latest, run/'submission'

    pipes, procs = [], []
    def save():
        nonlocal latest
        for pipe in pipes:
            pipe.send(('state', None))
        latest = save_checkpoint(run, step, dict(config=cfg, model=model.state_dict(),
            optimizer=opt.state_dict(), workers=[receive(p) for p in pipes],
            seconds=elapsed+time.monotonic()-started), checkpoints_to_keep=3)

    try:
        if step < budget:
            ctx = mp.get_context('spawn')
            for index in range(workers):
                pipe, child = ctx.Pipe()
                proc = ctx.Process(target=worker, args=(child, seed+1000*index, workers_state[index]), daemon=True)
                proc.start()
                child.close()
                pipes.append(pipe)
                procs.append(proc)
                pipe.send(('init', pool))
            features = np.stack([receive(p) for p in pipes])
            actor = deepcopy(model).cpu().eval()
            status('running')
        while step < budget:
            if stop.exists() or (pause_at is not None and step >= pause_at):
                save()
                status('paused')
                raise Paused()
            before = time.monotonic()
            length = min(rollout, (budget-step)//workers)
            actor.load_state_dict(model.state_dict())
            obs, actions, logps, values, rewards, dones = [], [], [], [], [], []
            for _ in range(length):
                x = torch.from_numpy(features)
                with torch.inference_mode():
                    dist = torch.distributions.Categorical(logits=actor(x))
                    action = dist.sample()
                    values.append(actor.value(x).numpy())
                    logps.append(dist.log_prob(action).numpy())
                obs.append(features)
                actions.append(action.numpy())
                for pipe, a in zip(pipes, action.tolist()):
                    pipe.send(('step', a))
                replies = [receive(p) for p in pipes]
                features = np.stack([r[0] for r in replies])
                rewards.append([r[1] for r in replies])
                dones.append([r[2] for r in replies])
                step += workers
                for i, r in enumerate(replies):
                    if r[3]:
                        log_row(run/'episodes.jsonl', dict(**r[3], global_step=step, worker=i,
                            population_version=spec['round']))
            def tensor(items):
                return torch.as_tensor(np.asarray(items), device=device)
            with torch.inference_mode():
                adv, ret = gae(tensor(rewards).float(), tensor(values), model.value(tensor(features)),
                               tensor(dones).float(), cfg['gamma'], cfg['gae_lambda'])
            metrics = update(model, opt, tensor(obs), tensor(actions), tensor(logps), adv, ret, PPO)
            if step == budget or step % cfg['checkpoint_every'] == 0:
                save()
            log_row(run/'metrics.jsonl', dict(**metrics, global_step=step,
                **{'charts/SPS': length*workers/(time.monotonic()-before)}))
            status('running')
    except Paused:
        raise
    except Exception as exc:
        status('failed', error=str(exc))
        raise
    finally:
        for pipe, proc in zip(pipes, procs):
            try: pipe.send(('close', None))
            except (OSError, EOFError): pass
            proc.join(3)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            pipe.close()
    folder = run/'submission'
    export_policy(deepcopy(model), folder, latest)
    validate_export(deepcopy(model), folder)
    atomic_write_json(run/'done.json', dict(checkpoint_sha256=sha(latest), seconds=elapsed+time.monotonic()-started))
    status('completed')
    return latest, folder
