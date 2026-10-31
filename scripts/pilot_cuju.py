"""Resumable compatibility checks followed by isolated throughput measurements."""
from __future__ import annotations
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json
from scripts.run_curriculum_experiment import experiment_lock


def main():
    root = Path('results/cuju_pilot')
    root.mkdir(parents=True,exist_ok=True)
    with experiment_lock(root):
        atomic_write_json(root/'runtime.json',dict(python=sys.version, platform=platform.platform(),
             upstream_compare_sha256=hashlib.sha256(Path('logs/reference-cuju/compare_with_grf.py').read_bytes()).hexdigest()))
        def run(name, arguments):
            target = root/(name+'.json')
            if target.exists():
                return json.loads(target.read_text())['exit_code'] == 0
            atomic_write_json(root/'status.json',dict(state='running',stage=name))
            if (root/'STOP').exists():
                atomic_write_json(root/'status.json',dict(state='paused',stage=name))
                (root/'STOP').unlink()
                raise SystemExit(0)
            with (root/(name+'.log')).open('w') as log:
                result = subprocess.run([sys.executable,*arguments],stdout=log,stderr=subprocess.STDOUT)
            atomic_write_json(target,dict(command=arguments,exit_code=result.returncode))
            print(name,result.returncode,flush=True)
            return result.returncode == 0
        # Avoid contaminating benchmark timings with the independent GRF diagnosis.
        while json.loads(Path('results/d2_e3_transfer/status.json').read_text())['state'] == 'running':
            atomic_write_json(root/'status.json',dict(state='waiting',stage='d2_e3_transfer'))
            if (root/'STOP').exists():
                (root/'STOP').unlink()
                atomic_write_json(root/'status.json',dict(state='paused',stage='waiting'))
                return
            time.sleep(5)
        checks = [run('selfcheck_cpu',['-m','cuju.check','--device','cpu']),
                  run('selfcheck_cuda',['-m','cuju.check','--device','cuda'])]
        cases = [('5_vs_5',1,0,0),('5_vs_5',1,0,7),('5_vs_5',0,1,7),
                 ('academy_empty_goal_close',1,0,7),('academy_run_to_score_with_keeper',1,0,7)]
        for scenario,left,right,seed in cases:
            checks.append(run(f'compare_{scenario}_l{left}_r{right}_s{seed}',
                 ['scripts/compare_cuju_local.py','--scenario',scenario,'--left',str(left),
                  '--right',str(right),'--seed',str(seed),'--steps','3001',
                  '--rewards','scoring,checkpoints','--state-interval','100']))
        configurations = [('grf',4,4),('cpu',4,4),('cpu',64,4),('cpu',256,8),('cuda',256,4),('cuda',1024,4)]
        for repeat in range(2):
            for backend,count,threads in configurations:
                name = f'bench_{backend}_{count}_r{repeat}'
                run(name,['scripts/benchmark_cuju_policy.py','--backend',backend,'--envs',str(count),
                          '--threads',str(threads),'--out',str(root/(name+'_measure.json'))])
        measures = [json.loads(p.read_text()) for p in sorted(root.glob('*_measure.json'))]
        atomic_write_json(root/'summary.json',dict(compatibility_checks_passed=all(checks), measures=measures))
        atomic_write_json(root/'status.json',dict(state='completed',stage='analysis',compatibility_checks_passed=all(checks)))


if __name__ == '__main__':
    main()
