"""Prepare the ABC pilot and validate its portable opponents."""
import json
from pathlib import Path

from scripts.db5_runtime import sha


PACKAGE = Path('reports/frente-c-20261110')


def fixed_pool():
    mapping = json.loads((PACKAGE / 'league.json').read_text())
    reference = json.loads((PACKAGE / 'bootstrap.json').read_text())
    folders = [(PACKAGE / mapping[key]).as_posix() for key in reference['opponents']]
    if len(folders) != 2:
        raise ValueError('Expected two frozen B0 opponents')
    hashes = json.loads((PACKAGE / 'sha256.json').read_text())
    for folder in [*folders, (PACKAGE / 'agent').as_posix()]:
        for name in ('policy.pt', 'agent.py', 'db5_encoder.py', 'manifest.yml'):
            path = Path(folder) / name
            if sha(path) != hashes[path.relative_to(PACKAGE).as_posix()]:
                raise ValueError(f'Unexpected contents in {path}')
    return [('builtin', 0.5), (folders[0], 0.25), (folders[1], 0.25)]


def initialize_actor(model, checkpoint):
    from core.checkpoint import load_checkpoint
    payload = load_checkpoint(checkpoint)['algorithm']
    if payload['config'].get('kind') != 'bc':
        raise ValueError('Expected a behavior-cloning checkpoint from imitate_e10')
    model.actor.load_state_dict({k.removeprefix('actor.'): v for k, v in payload['model'].items()
                                 if k.startswith('actor.')}, strict=True)


def assess(run, candidate, cfg, step, status, final, pause_error):
    from scripts.evaluate_population import evaluate
    from scripts.front_c_train import Paused
    targets = list(cfg.get('validation_opponents', cfg['fixed_pool']))
    start = cfg.get('test_seed_start', 14100000) if final else cfg.get('validation_seed_start', 14000000)
    count = cfg['final_eval_seeds'] if final else cfg['eval_seeds']
    if final:
        targets = cfg.get('test_opponents', targets + ['random', 'arena/template', (PACKAGE / 'agent').as_posix()])
    out = run / 'evaluations' / (f'final_gs{step}' if final else f'gs{step}')
    try:
        return evaluate(candidate, targets, list(range(start, start + count)), out, cfg['workers'],
                        run / 'STOP', lambda done, total: status('evaluating', evaluation_done=done,
                                                               evaluation_total=total))
    except Paused as exc:
        raise pause_error() from exc
