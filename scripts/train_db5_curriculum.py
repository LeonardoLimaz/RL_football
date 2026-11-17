"""E10: continuação pareada a partir do E8, com currículo ofensivo (Frente A).

python -m scripts.train_db5_curriculum --run runs/e10/control_seed97 --arm control
Crie RUN/STOP para pausar depois de uma atualização; remova-o e repita o comando para retomar.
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
from core.ppo_diagnostics import explained_variance
from networks.db5_ippo import DB5Policy, gae
from scripts.db5_runtime import validate_export, sha
from scripts.db5_export_io import export_policy
from scripts.db5_curriculum_runtime import worker, evaluate_match
from core.curriculum import CurriculumConfig, CurriculumController, FULL_GAME

SOURCE = Path('runs/e8_db5_seed83/milestones/checkpoint_gs5242880.pt')
REFERENCE = 'runs/e8_db5_seed83/snapshots/gs5242880'
FROZEN_POOL = [('builtin', .5), ('submissions/e6_credit_seed1_credit', .25)] + [
    (f'runs/e8_db5_seed83/snapshots/gs{s}', .0625) for s in (3670016,4194304,4718592,5242880)]


class PauseRequested(Exception):
    pass


@contextmanager
def lock_run(run):
    import fcntl  # O treino de futebol roda na imagem Docker Linux.
    with (run / '.lock').open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def receive(pipe):
    if not pipe.poll(120):
        raise TimeoutError('O coletor de futebol não respondeu em 120 segundos')
    value = pipe.recv()
    if isinstance(value, dict) and 'error' in value:
        raise RuntimeError(value['error'])
    return value


def opponent_pool(snapshots, reference):
    # Oponentes idênticos e congelados nos dois braços; a deriva da população não pode confundir as recompensas.
    return FROZEN_POOL


def update(model, optimizer, obs, actions, old_logp, advantages, returns, cfg, anchor=None, freeze_actor=False):
    flat = lambda x: x.reshape((-1,) + x.shape[3:])
    obs, actions, old_logp = flat(obs), flat(actions), flat(old_logp)
    adv, targets = advantages.flatten(), returns.flatten()
    with torch.no_grad():
        # Qualidade do crítico na escala física neste lote, antes de qualquer atualização.
        ev = explained_variance(model.value(obs), targets)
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
            value_loss = 0.5 * (model.normalized_value(obs[ids]) - targets[ids]).square().mean()
            entropy = dist.entropy().mean()
            if freeze_actor:  # aquecimento do crítico: só a perda de valor chega ao otimizador, o ator mantém os pesos
                loss = cfg['value_coef'] * value_loss
            else:
                loss = policy_loss + cfg['value_coef'] * value_loss - cfg['entropy_coef'] * entropy
            anchor_kl = torch.zeros(())
            if anchor is not None and cfg['kl_coef'] > 0:
                # KL(âncora || atual) mantém a política perto do ator imitado; ações mascaradas têm probabilidade 0 nos dois.
                with torch.no_grad():
                    anchor_logp = torch.log_softmax(anchor(obs[ids]), -1)
                anchor_kl = (anchor_logp.exp() * (anchor_logp - torch.log_softmax(model(obs[ids]), -1))).sum(-1).mean()
                if not freeze_actor:
                    loss = loss + cfg['kl_coef'] * anchor_kl
            if not torch.isfinite(loss):
                raise FloatingPointError('Perda do PPO não finita; o último checkpoint válido foi preservado')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean().item()
                metrics.append([value_loss.item(), entropy.item(), kl,
                                ((ratio - 1).abs() > cfg['clip']).float().mean().item(), float(anchor_kl)])
            if kl > cfg['target_kl']:
                stop = True
                break
        if stop:
            break
    out = dict(zip(('losses/value_loss', 'losses/entropy', 'losses/approx_kl', 'losses/clipfrac', 'losses/anchor_kl'),
                   np.mean(metrics, axis=0).tolist()))
    out['losses/explained_variance'] = ev
    return out


def gate(run, candidate, previous, cfg, step, status, final=False):
    out = run / 'evaluations' / (f'final_gs{step}' if final else f'gs{step}')
    out.mkdir(parents=True, exist_ok=True)
    targets = ['builtin', 'random', cfg['reference']]
    if final:
        targets.append('submissions/e2_seed1_final')
        targets.append('submissions/e6_credit_seed1_credit')
    if previous and previous != candidate:
        targets.append(previous)
    tasks = [(candidate, opponent, (5983000 if final else 4983000) + i, side)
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
        summary[opponent]['football_counters'] = {key: sum(r['football_counters'][key] for r in games)
            for key in games[0]['football_counters']}
    atomic_write_json(out / 'summary.json', summary)
    return summary


def train(args):
    run = args.run
    curriculum_config = CurriculumConfig.v2() if args.thresholds == 'v2' else CurriculumConfig()
    run.mkdir(parents=True, exist_ok=True)
    cfg = dict(algorithm='shared-IPPO-DB5-E10-v1', arm=args.arm, seed=args.seed, workers=args.workers,
        total_timesteps=args.steps, rollout=args.rollout, checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every, eval_seeds=args.eval_seeds, final_eval_seeds=args.final_eval_seeds, device=args.device,
        gamma=0.9995, gae_lambda=0.95, learning_rate=args.lr, adam_eps=args.adam_eps, init=args.init, actor_lr=args.actor_lr, kl_coef=args.kl_coef, freeze_actor_updates=args.freeze_actor_updates, epochs=5, minibatch=1024,
        clip=0.2, entropy_coef=args.entropy_coef, value_coef=1.0, max_grad_norm=0.5, target_kl=0.03,
        reference=REFERENCE, source=str(SOURCE), source_checkpoint_sha256=sha(SOURCE),
        diagnostic_sha256=sha('results/d7_db5_attack/summary.json'),
        reward='5 * scoring (no shaping, no command rewards) in both arms',
        entropy_schedule='constant .01',
        curriculum=(curriculum_config.to_dict() if args.arm == 'curriculum' else None), thresholds=args.thresholds,
        exercise_only=(args.exercise if args.arm == 'finish_only' else None), init_checkpoint=(str(args.init_checkpoint) if args.init_checkpoint else None),
        frozen_pool=[list(p) for p in FROZEN_POOL],
        players=4, scenario='5_vs_5', feature_normalization='LayerNorm114', popart_beta=0.99999,
        time_limit='finite-horizon terminal; no cross-match bootstrap',
        resume='restore optimizer, network, PopArt, RNGs and counters; restart partial engine matches',
        upstream='a89b2c230e68e37752be6bb912c39d87796039da')
    files = ['scripts/train_db5_curriculum.py', 'scripts/db5_curriculum_runtime.py', 'core/curriculum.py',
             'scripts/db5_attack_runtime.py', 'scripts/event_scenarios/e10_layout.py',
             'scripts/event_scenarios/e10_finish.py', 'scripts/event_scenarios/e10_approach.py', 'scripts/event_scenarios/e10_pass.py',
             'scripts/db5_export_io.py',
             'scripts/db5_runtime.py', 'networks/db5_ippo.py',
             'core/db5_encoder.py', 'core/checkpoint.py', 'envs/custom_envs/gfootball.py']
    cfg['source_sha256'] = {f: sha(f) for f in files}
    cfg['frozen_opponents_sha256'] = {folder: {str(p.relative_to(folder)): sha(p) for p in Path(folder).rglob('*')
        if p.is_file() and '__pycache__' not in str(p)} for folder, _ in FROZEN_POOL if folder != 'builtin'}
    cfg['reference_sha256'] = {p.name: sha(p) for p in Path(cfg['reference']).rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    config_path = run / 'config.yml'
    if config_path.exists():
        if yaml.safe_load(config_path.read_text()) != cfg:
            raise ValueError('A configuração ou o código do run mudou: use um novo diretório de run')
    else:
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    if (run / 'STOP').exists():
        print('STOP existe; remova-o explicitamente para retomar.', flush=True)
        return
    if (run / 'status.json').exists() and json.loads((run / 'status.json').read_text()).get('state') == 'completed':
        print('Run já concluído; resultados preservados.', flush=True)
        return
    torch.set_num_threads(1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA pedido, mas indisponível')
    device = torch.device(args.device)
    model = DB5Policy().to(device)
    if args.actor_lr is not None:
        if args.init == 'e8':
            raise ValueError('--actor-lr exige --init bc ou scratch (o estado do otimizador do E8 tem um só grupo)')
        groups = [dict(params=model.actor.parameters(), lr=args.actor_lr),
                  dict(params=[p for n, p in model.named_parameters() if not n.startswith('actor.')], lr=cfg['learning_rate'])]
        optimizer = torch.optim.Adam(groups, eps=cfg['adam_eps'])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], eps=cfg['adam_eps'])
    if args.init == 'e8':  # padrão: continua com os pesos, o estado do Adam e o PopArt do E8
        initial = load_checkpoint(SOURCE)['algorithm']
        model.load_state_dict(initial['model'])
        optimizer.load_state_dict(initial['optimizer'])
        # load_state_dict também restaura os hiperparâmetros do E8 (lr, eps): reaplica os deste run.
        for group in optimizer.param_groups:
            group['lr'], group['eps'] = cfg['learning_rate'], cfg['adam_eps']
    elif args.init == 'bc':  # ator e crítico pré-treinados por imitação, Adam novo
        if args.init_checkpoint is None:
            raise ValueError('--init bc exige --init-checkpoint')
        model.load_state_dict(load_checkpoint(args.init_checkpoint)['algorithm']['model'])
    anchor = None
    if args.kl_coef > 0:
        if args.init != 'bc':
            raise ValueError('--kl-coef ancora no ator imitado: use --init bc')
        anchor = deepcopy(model).eval().to(device)
        for parameter in anchor.parameters():
            parameter.requires_grad_(False)
    # args.init == 'scratch': inicialização aleatória, Adam novo (diagnóstico: esta rede consegue aprender a tarefa?)
    controller = CurriculumController(curriculum_config) if args.arm == 'curriculum' else None
    exercise_only = args.exercise if args.arm == 'finish_only' else None  # braço de diagnóstico: 100% dos episódios em um exercício
    full_fraction = curriculum_config.full_fraction if controller else (0.0 if exercise_only else 1.0)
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
            raise ValueError('Checkpoint e configuração não combinam')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        apply_rng_state(saved['rng'], cuda=device.type == 'cuda')
        step = saved['global_step']; updates = state['updates']; snapshots = state['snapshots']
        best = state['best']; best_score = state['best_score']; best_conceded = state['best_conceded']
        bad_gates = state['bad_gates']; next_eval = state['next_eval']
        saved_workers = state['workers']; recent.extend(state['recent']); elapsed_before = state['elapsed']
        if controller:
            controller.load_state_dict(state['curriculum'])
        last_save = step
        # Remove só as caudas não confirmadas dos logs deste run, não de runs históricos.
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
            process = ctx.Process(target=worker, args=(child, args.seed + i * 1000, saved_workers[i], full_fraction, i * 1500), daemon=True)
            process.start(); child.close()
            pipes.append(parent); processes.append(process)
        pool_spec = opponent_pool(snapshots, cfg['reference'])
        for pipe in pipes:
            pipe.send(('init', (pool_spec, controller.scenario if controller else exercise_only)))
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
                curriculum=controller.state_dict() if controller else None,
                elapsed=elapsed_before + time.monotonic() - started), checkpoints_to_keep=5)
            if permanent:
                import shutil
                destination = run / 'milestones' / checkpoint.name
                destination.parent.mkdir(exist_ok=True)
                # Um marco nunca é sobrescrito com estado posterior no mesmo passo.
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
                export_policy(deepcopy(model), folder, run / 'milestones' / checkpoint.name)
                if not (folder / 'check_probe.json').exists():
                    rng_state = gather_rng_state()
                    validate_export(deepcopy(model), folder)
                    apply_rng_state(rng_state, cuda=device.type == 'cuda')
                summary = gate(run, str(folder), best, cfg, step, status)
                builtin = summary['builtin']
                score = (builtin['wins'], builtin['goals_for'] - builtin['goals_against'])
                conceded = builtin['goals_against'] / builtin['games']
                severe = best_conceded is not None and conceded >= 20 and conceded >= best_conceded + 10
                bad_gates = bad_gates + 1 if severe else 0
                if best_score is None or tuple(score) > tuple(best_score):
                    best, best_score, best_conceded = str(folder), score, conceded
                    atomic_write_json(run / 'best.json', dict(submission=best, global_step=step,
                        summary=summary, provisional=True, selection='builtin wins then goal difference; small validation set'))
                if step > 0 and not severe and str(folder) not in snapshots:
                    snapshots.append(str(folder))
                next_eval = (step // args.eval_every + 1) * args.eval_every
                for pipe in pipes:
                    pipe.send(('pool', opponent_pool(snapshots, cfg['reference'])))
                for pipe in pipes:
                    receive(pipe)
                save()
                if bad_gates >= 2:
                    (run / 'STOP').write_text('Two consecutive severe 5v5 regressions. Review before resuming.')
                    status('paused', reason='severe_regression'); return
                if step >= args.steps:
                    # Seeds independentes reservadas; escolhe só pelo banco de validação anterior.
                    gate(run, best, str(folder) if best != str(folder) else None, cfg, step, status, final=True)
                    from arena.check import run_check
                    from dataclasses import asdict
                    report = run_check(best)
                    atomic_write_json(run / 'final_check.json', dict(verdict='PASS' if report.passed else 'FAIL',
                        findings=[asdict(f) for f in report.findings], matches=report.matches))
                    if not report.passed:
                        raise RuntimeError('A submissão selecionada falhou no arena.check final')
                    if controller:
                        atomic_write_json(run / 'curriculum_summary.json', dict(controller.summary(),
                            config=controller.config.to_dict(), transitions_log=controller.transitions))
                    status('completed'); return
                status('running')
            start_update = time.monotonic()
            rollout_model.load_state_dict(model.state_dict())
            observations, actions, logps, rewards, values, dones = [], [], [], [], [], []
            # Conta as transições reais do motor, não as quatro amostras de jogador.
            length = min(args.rollout, max(1, (args.steps - step + args.workers - 1) // args.workers))
            for _ in range(length):
                tensor = torch.from_numpy(features)
                with torch.inference_mode():
                    dist = torch.distributions.Categorical(logits=rollout_model(tensor))
                    action = dist.sample()
                    value = rollout_model.value(tensor)
                    logp = dist.log_prob(action)
                observations.append(features.copy()); actions.append(action.numpy())
                values.append(value.numpy()); logps.append(logp.numpy())
                for pipe, a in zip(pipes, action.tolist()):
                    pipe.send(('step', a))
                replies = [receive(p) for p in pipes]
                features = np.stack([r[0] for r in replies])
                rewards.append([r[1] for r in replies]); dones.append([r[2] for r in replies])
                step += args.workers
                changed = False
                for _, _, _, record in replies:
                    if record:
                        record['global_step'] = step
                        recent.append(record)
                        with (run / 'episodes.jsonl').open('a') as stream:
                            stream.write(json.dumps(record) + '\n')
                        event = controller.observe(record, step) if controller else None
                        if event:
                            changed = True
                            with (run / 'transitions.jsonl').open('a') as stream:
                                stream.write(json.dumps(event) + '\n')
                            print('CURRICULUM', json.dumps(event), flush=True)
                if changed:
                    for pipe in pipes:
                        pipe.send(('phase', controller.scenario))
                    for pipe in pipes:
                        receive(pipe)
            to_tensor = lambda x: torch.as_tensor(np.asarray(x), device=device)
            with torch.inference_mode():
                next_value = model.value(to_tensor(features))
                advantages, returns = gae(to_tensor(rewards).float(), to_tensor(values), next_value,
                    to_tensor(dones).float(), cfg['gamma'], cfg['gae_lambda'])
            update_cfg = cfg
            metrics = update(model, optimizer, to_tensor(observations), to_tensor(actions),
                             to_tensor(logps), advantages, returns, update_cfg, anchor=anchor,
                             freeze_actor=updates < args.freeze_actor_updates)
            updates += 1
            metrics.update(global_step=step, **{'charts/SPS': length * args.workers / (time.monotonic() - start_update),
                'db5/agent_samples': step * 4, 'db5/popart_std': model.value_std.item(),
                'db5/popart_mean': model.value_mean.item(), 'db5/pool_size': len(FROZEN_POOL)})
            exercise = [r for r in recent if r['scenario'] != FULL_GAME]
            if controller or exercise:
                metrics.update({'curriculum/phase': controller.phase if controller else 0,
                    'curriculum/exercise_scoring_rate_last100': (float(np.mean([r['score'][0] > r['score'][1] for r in exercise])) if exercise else None),
                    'curriculum/exercise_share_last100': len(exercise) / len(recent) if recent else None})
            # Só métricas de jogo completo: os exercícios ficam em curriculum/*.
            stats = [r for r in recent if r['scenario'] == FULL_GAME]
            if stats:
                scores = [r['score'][0] - r['score'][1] for r in stats]
                metrics.update({'football/scoring_mean_last100': float(np.mean(scores)),
                    'charts/episodic_return_mean_last100': float(np.mean([5 * (r['score'][0] - r['score'][1]) for r in stats])),
                    'db5/goals_for_last100': float(np.mean([r['score'][0] for r in stats])),
                    'db5/goals_against_last100': float(np.mean([r['score'][1] for r in stats])),
                    'db5/owned_pass_requests_last100': float(np.mean([r['owned_pass_requests'] for r in stats])),
                    'db5/owned_shot_requests_last100': float(np.mean([r['owned_shot_requests'] for r in stats])),
                    'db5/advanced_possession_fraction': sum(r['advanced_possession'] for r in stats) / max(1, sum(r['own_possession'] for r in stats))})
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
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--arm', choices=['control', 'curriculum', 'finish_only'], required=True)
    parser.add_argument('--seed', type=int, default=97)
    parser.add_argument('--lr', type=float, default=0.0005, help='taxa de aprendizado do PPO (padrão = E8)')
    parser.add_argument('--entropy-coef', type=float, default=0.01, help='bônus de entropia (padrão = E8)')
    parser.add_argument('--adam-eps', type=float, default=1e-5, help='epsilon do Adam (padrão = E8)')
    parser.add_argument('--thresholds', choices=['v1', 'v2'], default='v1', help='limiares das fases do currículo (v2 = revisados depois do piloto da seed 97)')
    parser.add_argument('--init', choices=['e8', 'scratch', 'bc'], default='e8', help='e8 = continua o checkpoint do E8; bc = parte de --init-checkpoint (imitação)')
    parser.add_argument('--init-checkpoint', type=Path, default=None, help='checkpoint com o modelo pré-treinado por imitação (--init bc)')
    parser.add_argument('--exercise', default='e10_finish', help='exercício usado pelo braço finish_only')
    parser.add_argument('--actor-lr', type=float, default=None, help='taxa de aprendizado do ator, separada (menor); --lr passa a valer só para o crítico')
    parser.add_argument('--kl-coef', type=float, default=0.0, help='peso do KL(ator imitado || ator atual); exige --init bc')
    parser.add_argument('--freeze-actor-updates', type=int, default=0, help='as N primeiras atualizações do PPO treinam só o crítico')
    parser.add_argument('--steps', type=int, default=262144)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--rollout', type=int, default=256)
    parser.add_argument('--eval-every', type=int, default=131072)
    parser.add_argument('--eval-seeds', type=int, default=2)
    parser.add_argument('--final-eval-seeds', type=int, default=20)
    parser.add_argument('--checkpoint-every', type=int, default=16384)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--pause-after-updates', type=int, default=0,
                        help='Pausa operacional para testar a retomada; não muda a configuração do treino')
    args = parser.parse_args()
    for key in ('steps', 'workers', 'rollout', 'eval_every', 'eval_seeds', 'final_eval_seeds', 'checkpoint_every'):
        if getattr(args, key) < 1:
            parser.error(f'{key} must be positive')
    args.run.mkdir(parents=True, exist_ok=True)
    with lock_run(args.run):
        train(args)


if __name__ == '__main__':
    main()


