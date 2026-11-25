"""Paired continuations of the selected ABC MAPPO. Run after scripts.run_abc."""
import argparse
import json
from pathlib import Path

from core.file_io import atomic_write_json
from scripts.db5_runtime import sha
from scripts.evaluate_population import evaluate, fingerprint
from scripts.integration_abc import fixed_pool
from scripts.run_abc import run_module


ABC = Path('runs/abc')
ROOT = Path('runs/opponent-study')
PREVIOUS = ABC / 'seed113/mappo'
PARENT_STEP = 131072
PARENT = PREVIOUS / 'milestones' / f'checkpoint_gs{PARENT_STEP}.pt'
ORIGINAL = PREVIOUS / 'snapshots' / f'gs{PARENT_STEP}'
BC = ABC / 'bc97/submission'
BC_CHECKPOINT = ABC / 'bc97/checkpoint_gs0.pt'
HELD_OUT = ROOT / 'scripted-v2'
VALIDATION = ['builtin', 'arena/template', BC.as_posix()]
VALIDATION_START = 15000000
TEST_START = 15100000
ARMS = ('control', 'mixed')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def freeze_rules():
    # Package the previously studied passing rules as a standalone arena opponent.
    HELD_OUT.mkdir(parents=True, exist_ok=True)
    code = Path('scripts/scripted_e10.py').read_text(encoding='utf-8')
    code += """

class Agent:
    def __init__(self, path):
        pass

    def reset(self):
        pass

    def act(self, observations):
        return decide_v2(observations)
"""
    files = {'agent.py': code, 'manifest.yml': 'team: e10-rules-v2\nmembers: []\ncontrolled_players: 4\ndeterministic: true\n'}
    for name, data in files.items():
        path = HELD_OUT / name
        if path.exists() and path.read_text(encoding='utf-8') != data:
            raise ValueError(f'Frozen opponent changed: {path}')
        if not path.exists():
            tmp = path.with_suffix('.tmp')
            tmp.write_text(data, encoding='utf-8')
            tmp.replace(path)


def prepare_arm(cfg, arm):
    from core.checkpoint import load_checkpoint
    old_pool = fixed_pool()
    mixed = list(zip(VALIDATION, (0.5, 0.25, 0.25)))
    pool = old_pool if arm == 'control' else mixed
    tests = VALIDATION + [name for name, _ in old_pool[1:]] + [HELD_OUT.as_posix(), 'random']
    parent = load_checkpoint(PARENT)
    state = parent['algorithm']
    if (parent['global_step'] != PARENT_STEP or state['config']['critic'] != 'mappo'
            or sha(PARENT) != read(ORIGINAL / 'source.json')['checkpoint_sha256']
            or state['config']['bc_sha256'] != cfg['bc_sha256']
            or state['config']['bc_sha256'] != read(BC / 'source.json')['checkpoint_sha256']):
        raise ValueError('Inconsistent ABC checkpoint, BC or frozen MAPPO reference')
    for key in ('gamma', 'gae_lambda', 'critic_goalkeeper', 'learning_rate', 'actor_lr', 'epochs',
                'minibatch', 'clip', 'entropy_coef', 'value_coef', 'max_grad_norm', 'target_kl'):
        if state['config'][key] != cfg[key]:
            raise ValueError(f'Continuation changed parent hyperparameter {key}')
    cfg.update(parent_checkpoint=PARENT.as_posix(), parent_sha256=sha(PARENT), parent_step=PARENT_STEP,
               fixed_pool=dict(pool), critic_warmup=0, validation_opponents=VALIDATION,
               test_opponents=tests, opponent_hashes={s: fingerprint(s) for s in tests},
               validation_seed_start=VALIDATION_START, test_seed_start=TEST_START)
    return pool


def execute(seed):
    from scripts.train_db5 import lock_run
    run = ROOT / f'seed{seed}'
    run.mkdir(parents=True, exist_ok=True)
    with lock_run(run):
        freeze_rules()
        candidates = {'original': ORIGINAL.as_posix(), 'bc': BC.as_posix()}
        sources = {}
        for arm in ARMS:
            dest = run / arm
            print(f'Iniciando {arm} a partir do MAPPO {PARENT_STEP}, seed {seed}', flush=True)
            run_module('train_db5', '--config', 'configs/abc.yml', '--abc-bc', BC_CHECKPOINT,
                       '--opponent-study', arm, '--critic', 'mappo', '--seed', seed, '--run', dest)
            status_file = dest / 'status.json'
            if not status_file.exists() or read(status_file)['state'] != 'completed':
                print(f'Experimento interrompido em {dest}', flush=True)
                return
            candidates[arm] = read(dest / 'best.json')['submission']
            sources[arm] = dest / 'evaluations' / f"final_gs{read(status_file)['global_step']}"
        plan = read(sources['control'] / 'schedule.json')
        other = read(sources['mixed'] / 'schedule.json')
        for key in ('opponents', 'seeds', 'sides'):
            if plan[key] != other[key]:
                raise ValueError(f'Different test schedules: {key}')
        for name in ('original', 'bc'):
            sources[name] = run / f'test-{name}'
            evaluate(candidates[name], plan['opponents'], plan['seeds'], sources[name], 4)
        atomic_write_json(run / 'comparison.json', dict(seed=seed, parent_step=PARENT_STEP,
            candidates=candidates, held_out=HELD_OUT.as_posix(),
            results={name: read(folder / 'summary.json') for name, folder in sources.items()}))
        print(f"Comparação final salva em {run / 'comparison.json'}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=167)
    execute(parser.parse_args().seed)
