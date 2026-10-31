"""Isolated-process GRF/cuju throughput with the same frozen E3 policy."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['grf','cpu','cuda'], required=True)
    p.add_argument('--envs', type=int, required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = 'cuda' if args.backend == 'cuda' else 'cpu'
    policy = torch.jit.load('submissions/e3_curriculum_seed1_direct/weights/policy.pt', map_location=device).eval()
    memory = {}
    if args.backend == 'grf':
        import gymnasium as gym
        import envs.custom_envs  # noqa: F401
        env = gym.vector.AsyncVectorEnv([lambda: gym.make('GFootball/5_vs_5-v0',
              representation='simple115v2', rewards='scoring,checkpoints',
              controlled_players=1, opponent='builtin') for _ in range(args.envs)])
        obs, _ = env.reset(seed=args.seed)
        previous_done = torch.zeros(args.envs, dtype=torch.bool).numpy()
        def step():
            nonlocal obs, previous_done
            act = policy(torch.from_numpy(obs)).numpy()
            obs, _, term, trunc, _ = env.step(act)
            real = args.envs - int(previous_done.sum())
            previous_done = term | trunc
            return real
    else:
        import cuju
        options = dict(environment_count=args.envs, device=device, threads=args.threads,
                       representation='simple115v2', rewards='scoring,checkpoints',
                       numpy_legacy=False, seed=args.seed)
        estimate = cuju.memory_estimate('5_vs_5_l1_r0', **options)
        memory = dict(buffers_estimate=int(estimate), kernels_estimate=int(estimate.local_memory_bytes))
        if device == 'cuda':
            free, total = torch.cuda.mem_get_info()
            memory.update(free_before=int(free), total=int(total))
            if int(estimate) + estimate.local_memory_bytes > free * .8:
                args.out.write_text(json.dumps(dict(state='skipped_memory', backend=args.backend,
                                    envs=args.envs, memory=memory)), encoding='utf-8')
                return
        env = cuju.BatchEnvironment('5_vs_5_l1_r0', **options)
        obs = env.reset()
        def step():
            nonlocal obs
            action = policy(obs).to(torch.int32)
            obs, _, _, _ = env.step(action)
            return args.envs
    try:
        with torch.inference_mode():
            for _ in range(100):
                step()
            if device == 'cuda':
                torch.cuda.synchronize()
            started = time.perf_counter()
            transitions = 0
            for _ in range(args.steps):
                transitions += step()
            if device == 'cuda':
                torch.cuda.synchronize()
            seconds = time.perf_counter()-started
        data = dict(state='completed', backend=args.backend, envs=args.envs, threads=args.threads,
                    steps=args.steps, seed=args.seed, transitions=transitions, seconds=seconds,
                    transitions_per_second=transitions/seconds, memory=memory,
                    scope='environment plus deterministic policy inference; excludes PPO updates')
        args.out.write_text(json.dumps(data,indent=2),encoding='utf-8')
        print(json.dumps(data),flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
