"""Frozen-checkpoint E7 evaluation; diagnostics never feed back into training."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import numpy as np
from core.checkpoint import load_checkpoint
from core.file_io import atomic_write_json
from core.football_credit import episode_credit
from core.football_events_v2 import analyze_v2
from scripts.e7_collector import initialize_worker,collect_batch,ALL_SCENARIOS
from scripts.run_curriculum_experiment import check_stop,sha
from scripts.collect_event_validation import collect


def evaluate_academies(root,checkpoint,label,out,count):
    out.mkdir(parents=True,exist_ok=True)
    weights={k:v.numpy() for k,v in load_checkpoint(checkpoint)['algorithm']['agent_state_dict'].items()}
    plan=dict(checkpoint_sha256=sha(checkpoint),scenarios=list(ALL_SCENARIOS),count=count,seed_start=900000,
              modes=['argmax','sampling'],detector='v2_bounded_prefix')
    signature=out/f'{label}_plan.json'
    if signature.exists(): assert json.loads(signature.read_text())==plan
    else: atomic_write_json(signature,plan)
    tasks=[(scenario,mode,i) for scenario in ALL_SCENARIOS for mode in ('argmax','sampling') for i in range(count)]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=initialize_worker) as pool:
        for offset in range(0,len(tasks),4):
            check_stop(root); jobs={}
            for scenario,mode,i in tasks[offset:offset+4]:
                target=out/f'{label}_{scenario}_{mode}_{i}.json'
                if target.exists(): continue
                f=pool.submit(collect_batch,weights,i,1,900000,1,'control',0,mode=='argmax',True,scenario)
                jobs[f]=(target,scenario,mode,i)
            for f in as_completed(jobs):
                target,scenario,mode,i=jobs[f]; episodes,_=f.result(); ep=episodes[0]
                _,credit=episode_credit(ep['rewards'],ep['actions'],ep['players'],ep['events'],False)
                atomic_write_json(target,dict(label=label,scenario=scenario,mode=mode,index=i,seed=ep['seed'],
                    steps=len(ep['actions']),score=float(ep['rewards'].sum()),behavior=ep['diagnostic'],
                    events=dict(Counter(e['kind'] for e in ep['events'])),**credit))
    print(f'Academies completed: {label}',flush=True)


def summarize_academies(out,count):
    rows=[json.loads(p.read_text()) for p in out.glob('*.json') if not p.name.endswith('_plan.json') and p.name!='summary.json']
    summary=[]
    for label in ('E6','control','curriculum'):
        for scenario in ALL_SCENARIOS:
            for mode in ('argmax','sampling'):
                group=[r for r in rows if (r['label'],r['scenario'],r['mode'])==(label,scenario,mode)]
                assert len(group)==count
                contacts=[c for r in group for c in r['behavior']['shot_contacts']]
                summary.append(dict(label=label,scenario=scenario,mode=mode,episodes=count,
                    goals=sum(r['score']>0 for r in group),goal_rate=float(np.mean([r['score']>0 for r in group])),
                    max_owned_progress_mean=float(np.mean([r['behavior']['max_owned_progress'] for r in group])),
                    owned_forward_distance_mean=float(np.mean([r['behavior']['owned_forward_distance'] for r in group])),
                    shot_contacts=len(contacts),advanced_contacts=sum(c['advanced'] for c in contacts),
                    opponent_recoveries=sum(r['behavior']['opponent_recoveries'] for r in group),
                    goal_credits=sum(r['goal_credits'] for r in group),assist_credits=sum(r['assist_credits'] for r in group)))
    atomic_write_json(out/'summary.json',dict(summary=summary,training_seeds=1,note='Development evaluation; coordinates normalized, contacts heuristic.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,mode in zip(axes,('argmax','sampling')):
        matrix=np.array([[next(r['goal_rate'] for r in summary if (r['label'],r['scenario'],r['mode'])==(label,s,mode))
                          for s in ALL_SCENARIOS] for label in ('E6','control','curriculum')])
        ax.imshow(matrix,vmin=0,vmax=1,cmap='YlGn',aspect='auto')
        ax.set(xticks=range(6),xticklabels=['close','pass empty','keeper','near','mid','far'],yticks=range(3),yticklabels=['E6','control','curriculum'],title=mode)
        for (i,j),v in np.ndenumerate(matrix): ax.text(j,i,f'{v:.0%}',ha='center',va='center')
    fig.suptitle(f'E7 · gols por episódio · {count} seeds por cenário/modo')
    fig.savefig(out/'goal_rates.png',dpi=170); plt.close(fig)


def evaluate_field(root,submissions,out,count=3):
    """Small paired raw-trajectory diagnostic, separate from 280 arena matches."""
    out.mkdir(parents=True,exist_ok=True)
    cases=[dict(id=f'{arm}_{side}_{seed}',arm=arm,side=side,seed=seed,scenario='5_vs_5',limit=3001,policy=str(path))
           for seed in range(901000,901000+count) for arm,path in submissions.items() for side in ('left','right')]
    signature=out/'plan.json'
    if signature.exists(): assert json.loads(signature.read_text())['cases']==cases
    else: atomic_write_json(signature,dict(cases=cases,note='Paired 5v5 shot/possession diagnostic; builtin.'))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for offset in range(0,len(cases),4):
            check_stop(root)
            jobs=[pool.submit(collect,c,out) for c in cases[offset:offset+4]]
            for f in jobs: f.result()
    summaries=[]
    for case in cases:
        rows=[json.loads(s) for s in (out/(case['id']+'.jsonl')).read_text().splitlines()]
        events=analyze_v2(rows); contacts=[e for e in events if e['kind']=='kick_candidate' and e['kick_kind']=='shot']
        forward=0.; recoveries=0; owned_steps=0
        for r in rows:
            b,a=r['before'],r['after']; p=b['active']
            owned=b['ball_owned_team']==0 and b['ball_owned_player']==p
            owned_steps+=int(owned)
            if owned and a['ball_owned_team']==0 and a['ball_owned_player']==p:
                forward+=max(0.,a['ball'][0]-b['ball'][0])
            recoveries+=int(b['ball_owned_team']!=1 and a['ball_owned_team']==1)
        summaries.append(dict(case=case['id'],arm=case['arm'],seed=case['seed'],side=case['side'],
            score=rows[-1]['after']['score'],owned_steps=owned_steps,owned_forward_distance=forward,
            opponent_recoveries=recoveries,contacts=contacts,
            advanced_contacts=sum(e['origin'][0]>=.6 and abs(e['origin'][1])<=.2 for e in contacts),
            own_half_contacts=sum(e['origin'][0]<0 for e in contacts)))
    atomic_write_json(out/'summary.json',dict(matches=summaries,note='Diagnostic subset, no official contact/shot labels; sum of forward distance can include repeated movement.'))
