"""Frozen E3 cross-evaluation; episode-level resume and shared-observation probes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import gymnasium as gym
import envs.custom_envs  # noqa: F401
from core.checkpoint import load_checkpoint
from core.config_loader import load_config
from core.file_io import atomic_write_json
from networks import get_network
from scripts.run_curriculum_experiment import experiment_lock

SCENARIOS = ['academy_empty_goal_close', 'academy_run_to_score_with_keeper', '5_vs_5']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_from_checkpoint(path):
    cfg, _ = load_config(str(Path(path).parent / 'config.yml'))
    stub = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (115,), np.float32),
                           single_action_space=gym.spaces.Discrete(19))
    model = get_network(cfg.network)(stub, **cfg.network_kwargs)
    model.load_state_dict(load_checkpoint(path, map_location='cpu')['algorithm']['agent_state_dict'])
    return model.eval()


def evaluate_cell(task):
    root, label, checkpoint, scenario, seed_start, episodes = task
    torch.set_num_threads(1)
    root = Path(root)
    folder = root / 'episodes' / label / scenario
    folder.mkdir(parents=True, exist_ok=True)
    model = model_from_checkpoint(checkpoint)
    env = gym.make('GFootball/' + scenario + '-v0', rewards='scoring', controlled_players=1,
                   representation='simple115v2', opponent='builtin')
    try:
        for i in range(episodes):
            if (root / 'STOP').exists():
                break
            target = folder / f'{i:03d}.json'
            if target.exists():
                continue
            obs, _ = env.reset(seed=seed_start + i)
            row = dict(seed=seed_start + i, label=label, scenario=scenario, steps=0, score=0.,
                       possession_steps=0, near_goal_possession_steps=0, shot_requests=0,
                       pass_requests=0, shot_with_ball=0, pass_with_ball=0,
                       shot_probability_sum=0., pass_probability_sum=0.,
                       near_goal_shot_probability_sum=0., action_counts=[0]*19)
            probes, contexts = [], []
            done = False
            while not done:
                raw = env.unwrapped.raw_observations()[0]
                has_ball = raw['ball_owned_team'] == 0 and raw['ball_owned_player'] == raw['active']
                near = has_ball and raw['ball'][0] >= .64 and abs(raw['ball'][1]) <= .27
                with torch.inference_mode():
                    logits = model.actor(torch.as_tensor(obs, dtype=torch.float32)[None])[0]
                    probs = logits.softmax(-1)
                    action = int(logits.argmax())
                row['action_counts'][action] += 1
                row['shot_requests'] += int(action == 12)
                row['pass_requests'] += int(action in (9, 10, 11))
                row['possession_steps'] += int(has_ball)
                row['near_goal_possession_steps'] += int(near)
                if has_ball:
                    row['shot_with_ball'] += int(action == 12)
                    row['pass_with_ball'] += int(action in (9, 10, 11))
                    row['shot_probability_sum'] += float(probs[12])
                    row['pass_probability_sum'] += float(probs[9:12].sum())
                if near:
                    row['near_goal_shot_probability_sum'] += float(probs[12])
                # Fixed cadence, including no-possession states; same saved observations
                # will later be scored by every policy without replaying the simulator.
                if row['steps'] % 20 == 0:
                    probes.append(np.asarray(obs).copy())
                    contexts.append([int(has_ball), int(near)])
                obs, reward, term, trunc, _ = env.step(action)
                row['score'] += float(reward)
                row['steps'] += 1
                done = term or trunc
                if row['steps'] > 3001:
                    raise RuntimeError('Unexpected scenario horizon')
            row['goals_for'], row['goals_against'] = map(int, env.unwrapped.raw_observations()[0]['score'])
            # Commit JSON last: interrupted probe writes get replaced on resume.
            np.savez_compressed(target.with_suffix('.npz'), observations=np.stack(probes),
                                contexts=np.array(contexts, dtype=np.int8))
            atomic_write_json(target, row)
            print(f'{label} {scenario} {i+1}/{episodes}: {row["goals_for"]}-{row["goals_against"]}', flush=True)
    finally:
        env.close()


def summarize(root, plan):
    rows = [json.loads(p.read_text()) for p in sorted((root/'episodes').rglob('*.json'))]
    groups = []
    for label in plan['models']:
        for scenario in SCENARIOS:
            subset = [r for r in rows if r['label'] == label and r['scenario'] == scenario]
            if not subset:
                continue
            item = dict(label=label, scenario=scenario, episodes=len(subset))
            for key in ['steps','score','goals_for','goals_against','possession_steps',
                        'near_goal_possession_steps','shot_requests','pass_requests',
                        'shot_with_ball','pass_with_ball','shot_probability_sum',
                        'pass_probability_sum','near_goal_shot_probability_sum']:
                item[key] = sum(r[key] for r in subset)
            item['positive_score_rate'] = sum(r['score'] > 0 for r in subset)/len(subset)
            item['mean_score'] = item['score']/len(subset)
            for name, numerator, denominator in [
                ('mean_shot_probability_possession','shot_probability_sum','possession_steps'),
                ('mean_pass_probability_possession','pass_probability_sum','possession_steps'),
                ('mean_shot_probability_near_goal','near_goal_shot_probability_sum','near_goal_possession_steps')]:
                item[name] = item[numerator]/item[denominator] if item[denominator] else None
            groups.append(item)
    atomic_write_json(root/'summary.json', dict(groups=groups, episodes=len(rows)))
    if len(rows) != len(plan['models'])*len(SCENARIOS)*plan['episodes']:
        return False
    common = []
    for source in plan['models']:
        for scenario in SCENARIOS:
            paths = sorted((root/'episodes'/source/scenario).glob('*.npz'))
            samples = [np.load(p) for p in paths]
            obs = torch.from_numpy(np.concatenate([s['observations'] for s in samples]))
            ctx = np.concatenate([s['contexts'] for s in samples])
            for sample in samples:
                sample.close()
            for label, entry in plan['models'].items():
                model = model_from_checkpoint(entry['checkpoint'])
                with torch.inference_mode():
                    logits = model.actor(obs)
                    prob, actions = logits.softmax(-1).numpy(), logits.argmax(-1).numpy()
                for context, mask in [('all',np.ones(len(ctx),bool)), ('possession',ctx[:,0].astype(bool)),
                                      ('near_goal_possession',ctx[:,1].astype(bool))]:
                    n = int(mask.sum())
                    common.append(dict(source=source, scenario=scenario, model=label, context=context, samples=n,
                        shot_probability=float(prob[mask,12].mean()) if n else None,
                        pass_probability=float(prob[mask,9:12].sum(-1).mean()) if n else None,
                        shot_argmax_rate=float((actions[mask] == 12).mean()) if n else None,
                        pass_argmax_rate=float(np.isin(actions[mask],[9,10,11]).mean()) if n else None))
    atomic_write_json(root/'common_observations.json', common)
    lines = ['# Diagnóstico cruzado E3', '',
             'Políticas congeladas, argmax, scoring; mesmas seeds por cenário. Valores de posse medidos antes da ação.', '',
             '| Modelo | Cenário | Episódios | Saldo médio | Sucesso (>0) | Chutes com posse | Passes com posse |',
             '|---|---|---:|---:|---:|---:|---:|']
    for g in groups:
        lines.append(f'| {g["label"]} | {g["scenario"]} | {g["episodes"]} | {g["mean_score"]:.3f} | '
                     f'{g["positive_score_rate"]:.1%} | {g["shot_with_ball"]} | {g["pass_with_ball"]} |')
    lines += ['', 'Probabilidades condicionadas em summary.json; comparações nas mesmas observações em common_observations.json.',
              'Estados são amostrados a cada 20 passos. Amostras correlacionadas não são réplicas independentes de treino.']
    (root/'results.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results/d2_e3_transfer'))
    p.add_argument('--episodes',type=int,default=20)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed-start',type=int,default=2026110100)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    with experiment_lock(args.out):
        state = json.loads(Path('runs/experiments/e3_curriculum_seed1/state.json').read_text())
        checkpoints = {'E2':state['phases']['curriculum_1']['source']}
        checkpoints.update({k:state['phases'][k]['checkpoint'] for k in
                            ['curriculum_1','curriculum_2','curriculum_3','direct_3']})
        plan = dict(models={k:dict(checkpoint=v,sha256=digest(v)) for k,v in checkpoints.items()},
                    scenarios=SCENARIOS,episodes=args.episodes,seed_start=args.seed_start,
                    selection='argmax',rewards='scoring',schema_version=1,
                    script_sha256=digest(__file__))
        target = args.out/'plan.json'
        if target.exists():
            assert json.loads(target.read_text()) == plan, 'Plan/source changed; use a new output directory'
        else:
            atomic_write_json(target,plan)
        def status(state):
            atomic_write_json(args.out/'status.json',dict(state=state,
                episodes_completed=len(list((args.out/'episodes').rglob('*.json'))),
                episodes_total=len(checkpoints)*3*args.episodes,updated_at=datetime.now(timezone.utc).isoformat()))
        status('running')
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(evaluate_cell,(str(args.out),label,path,scenario,
                            args.seed_start+1000*j,args.episodes))
                           for label,path in checkpoints.items() for j,scenario in enumerate(SCENARIOS)]
                for future in as_completed(futures):
                    future.result()
                    status('running')
            complete = summarize(args.out,plan)
            status('completed' if complete else 'paused')
            if not complete and (args.out/'STOP').exists():
                (args.out/'STOP').unlink()
        except BaseException:
            status('failed')
            raise


if __name__ == '__main__':
    main()
