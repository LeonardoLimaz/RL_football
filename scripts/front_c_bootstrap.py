"""Generate two frozen opponents entirely from a clean checkout."""
import argparse
import json
from pathlib import Path
import signal

from core.file_io import atomic_write_json
from scripts.db5_runtime import sha
from scripts.front_c_train import train_segment, Paused
from scripts.train_db5 import lock_run

BASE = '03bfc8faeb142a4a3113eaffcbb04e5848dd1283'
TRAIN_FILES = ('scripts/front_c_train.py','scripts/front_c_bootstrap.py','scripts/train_db5.py',
               'scripts/db5_runtime.py','scripts/db5_export_io.py','core/checkpoint.py',
               'core/db5_encoder.py','networks/db5_ippo.py','envs/custom_envs/gfootball.py')


def bootstrap(root, steps, device, workers=4, pause_at=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(base=BASE, steps=steps, device=device, workers=workers,
                source={name:sha(name) for name in TRAIN_FILES})
    path = root/'bootstrap-plan.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError('Bootstrap plan changed; choose a fresh root')
    atomic_write_json(path, plan)
    stop = root/'STOP'
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.touch())
    source, snapshots = None, []
    for index in range(2):
        spec = dict(steps=steps//2, workers=workers, rollout=256, seed=83+index*10007,
                    checkpoint_every=8192, round=index, source_code=plan['source'])
        run=root/'B0'/f'r{index+1}'
        source, folder = train_segment(run, spec, source, [('builtin',1.)], stop, device,
                                      pause_at if index == 0 else None)
        snapshots.append(str(folder))
    out = dict(checkpoint=str(source), checkpoint_sha256=sha(source), opponents=snapshots,
               policy_hashes=[sha(Path(p)/'policy.pt') for p in snapshots])
    if len(set(out['policy_hashes'])) != 2:
        raise ValueError('Both exported opponent files are identical')
    atomic_write_json(root/'bootstrap.json', out)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--steps', type=int, default=524288)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--pause-at', type=int)
    a=p.parse_args()
    if a.steps <= 0 or a.workers <= 0 or a.steps % (2*a.workers):
        p.error('steps must be divisible by 2 * workers')
    a.root.mkdir(parents=True, exist_ok=True)
    with lock_run(a.root):
        try: bootstrap(a.root,a.steps,a.device,a.workers,a.pause_at)
        except Paused: print('Paused at checkpoint',flush=True)

if __name__ == '__main__':
    main()
