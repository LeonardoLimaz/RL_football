"""Rebuild B0, compare fixed/adaptive/self-play leagues, then audit held-out games."""
import argparse
import hashlib
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import time

import torch

from arena.check import run_check
from core.file_io import atomic_write_json
from core.population import distribution
from scripts.db5_runtime import sha
from scripts.evaluate_population import evaluate, fingerprint
from scripts.front_c_bootstrap import bootstrap, TRAIN_FILES
from scripts.front_c_train import train_segment, Paused
from scripts.front_c_identity import actor_id, compare_histories
from scripts.train_db5 import lock_run


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f'Experiment identity changed: {path}')
    atomic_write_json(path,data)


def official(folder, out):
    identity = fingerprint(str(folder))
    if out.exists():
        r=read(out)
        if r['identity'] != identity or r['verdict'] != 'PASS':
            raise ValueError(f'Invalid previous arena check: {out}')
        return
    report=run_check(str(folder))
    atomic_write_json(out,dict(identity=identity,verdict='PASS' if report.passed else 'FAIL',
                               findings=[asdict(f) for f in report.findings],matches=report.matches))
    if not report.passed:
        raise RuntimeError(f'arena.check failed for {folder}')


def choose(candidates, panel):
    def rank(entry):
        group=[entry['summary'][p] for p in panel]
        return (sum(g['score'] for g in group)/len(group),
                sum(g['goal_diff'] for g in group)/len(group),-entry['step'])
    return max(candidates,key=rank)


def run(root, cfg, bootstrap_data, device, stop):
    sources = set(TRAIN_FILES) | {'scripts/run_front_c.py','scripts/evaluate_population.py',
        'scripts/db5_attack_runtime.py','core/population.py','scripts/front_c_identity.py'}
    refs = bootstrap_data['opponents']
    base = dict(zip(['builtin']+refs,[.5,.25,.25]))
    panel=list(base)
    oids={p:fingerprint(p) for p in panel+[cfg['held_out']]}
    try:
        engine=subprocess.check_output(['git','-c','safe.directory=/opt/football','-C','/opt/football','rev-parse','HEAD'],text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        engine='unavailable'
    provenance=dict(torch=str(torch.__version__),python=platform.python_version(),engine=engine,device=device,
                    gpu=torch.cuda.get_device_name(0) if device=='cuda' else None)
    protocol=dict(experiment='Frente C: IPPO 5x5',config=cfg,bootstrap=bootstrap_data,ids=oids,
                  source={f:sha(f) for f in sorted(sources)},environment=provenance)
    fixture(root/'plan.json',protocol)
    stages={}
    def status(state,active,**details):
        atomic_write_json(root/'experiment_status.json',dict(experiment='Frente C',state=state,
            active_run=str(active),updated_at=datetime.now(timezone.utc).isoformat(),**details))

    def assess(candidate, opponents, start, count, category, segment):
        # A common path also shares observations for physically identical candidates/schedules.
        key=hashlib.sha256((str(candidate)+':'+fingerprint(str(candidate))).encode()).hexdigest()[:24]
        out=root/'games'/category/key
        status('evaluating',segment,arm=category)
        return evaluate(candidate,opponents,list(range(start,start+count)),out,cfg['eval_workers'],stop,
                lambda done,total:status('evaluating',segment,arm=category,matches_done=done,matches_total=total))

    for folder in refs:
        official(folder,Path(folder).parent/'official.json')
    diversity=compare_histories(*refs)
    atomic_write_json(root/'b0_diversity.json',diversity)
    if diversity['actor_ids'][0] == diversity['actor_ids'][1]:
        raise ValueError('Training did not produce two distinct frozen actors')
    b0=refs[-1]
    b0_val=assess(b0,panel,8100000,cfg['validation_seed_count'],'validation',Path(b0).parent)
    def series(tag,seed,length,nrounds,arms):
        base_entry=dict(step=0,submission=b0,summary=b0_val)
        for arm in arms:
            rundir=root/tag/f'seed{seed}'/arm
            rundir.mkdir(parents=True,exist_ok=True)
            source=Path(bootstrap_data['checkpoint'])
            recent=[]
            probs=dict(base)
            scores=None
            prev_raw=None
            candidates=[base_entry]
            history=[]
            for index in range(nrounds):
                if stop.exists(): raise Paused()
                # All arms have exactly the same first rollout policy, opponents and seed.
                # Compute that first round once per seed and account for it in every arm.
                segment=root/tag/f'seed{seed}'/'shared-r1' if index==0 else rundir/f'r{index+1}'
                status('running',segment,arm=f'{tag}/{seed}/{arm}',phase=index+1)
                pool=list(probs.items())
                spec=dict(steps=length,workers=cfg['workers'],rollout=cfg['rollout'],
                    seed=seed+10007*index,checkpoint_every=cfg['checkpoint_every'],round=index+1,
                    population_hashes={p:fingerprint(p) for p in probs},source_code=protocol['source'])
                source,folder=train_segment(segment,spec,source,pool,stop,device)
                history.append(dict(round=index+1,step=(index+1)*length,submission=str(folder),
                    checkpoint=str(source),weights=probs,ids=spec['population_hashes'],scores_used=scores if arm!='C0' else None,
                    segment=str(segment),seconds=read(segment/'done.json')['seconds']))
                if index<nrounds-1:
                    raw=assess(folder,panel,8200000+100*index,cfg['adapt_seed_count'],f'adapt-r{index+1}',segment)
                    current={p:raw[p]['score'] for p in panel}
                    scores={p:(current[p]+prev_raw[p])/2 for p in panel} if prev_raw else current
                    prev_raw=current
                    history[-1]['scores_observed']=current
                    if arm=='C2':
                        official(folder,segment/'official.json')
                        duplicate=actor_id(folder) in {actor_id(s) for s in refs+recent}
                        before_slots=list(recent)
                        if not duplicate:
                            recent=(recent+[str(folder)])[-2:]
                        history[-1]['own_snapshot_admitted']=not duplicate
                        history[-1]['admission_reason']='duplicate actor' if duplicate else 'new actor, arena PASS'
                        history[-1]['retired_oldest']=[s for s in before_slots if s not in recent]
                    probs=distribution(base,scores if arm!='C0' else None,recent if arm=='C2' else ())
                if index+1 in (nrounds//2,nrounds):
                    val=assess(folder,panel,8100000,cfg['validation_seed_count'],'validation',segment)
                    candidates.append(dict(step=(index+1)*length,submission=str(folder),summary=val))
                atomic_write_json(rundir/'population_history.json',history)
            best=choose(candidates,panel)
            picked=dict(arm=arm,seed=seed,best=best,last=candidates[-1],history=history,
                        milestones=candidates,selection='mean panel score, mean goal diff, earliest step')
            atomic_write_json(rundir/'selection.json',picked)
            stages[(tag,seed,arm)]=picked

    series('pilot',cfg['pilot_seed'],cfg['pilot_round_steps'],2,('C0','C1'))
    for seed in cfg['seeds']:
        series('study',seed,cfg['round_steps'],cfg['rounds'],('C0','C1','C2'))
    held=panel+['random',cfg['held_out']]
    for (tag,seed,arm),entry in stages.items():
        if tag!='study': continue
        for label in ('best','last'):
            p=entry[label]['submission']
            summary=assess(p,held,8300000,cfg['test_seed_count'],'test',Path(p).parent)
            atomic_write_json(root/tag/f'seed{seed}'/arm/f'test_{label}.json',summary)
    # For deployment choose a single candidate strictly on validation, including B0.
    finalists=[e['best'] for k,e in stages.items() if k[0]=='study']
    winner=choose(finalists,panel)
    official(winner['submission'],root/'final_check.json')
    atomic_write_json(root/'selected.json',winner)
    from scripts.report_front_c import report
    report(root)
    status('completed',Path(winner['submission']).parent,arm='final')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/frente_c.json'))
    p.add_argument('--root',type=Path,default=Path('runs/front_c'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    cfg=read(a.config)
    if a.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    a.root.mkdir(parents=True,exist_ok=True)
    with lock_run(a.root):
        try:
            data=bootstrap(a.root,cfg['b0_steps'],a.device,cfg['workers'])
            run(a.root,cfg,data,a.device,a.root/'STOP')
        except Paused:
            atomic_write_json(a.root/'experiment_status.json',dict(experiment='Frente C',state='paused',
                updated_at=datetime.now(timezone.utc).isoformat()))
        except Exception as exc:
            atomic_write_json(a.root/'failure.json',dict(error=str(exc),time=datetime.now(timezone.utc).isoformat()))
            raise

if __name__ == '__main__':
    main()
