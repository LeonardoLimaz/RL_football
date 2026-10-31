"""E7 matched continuation of E6 with frozen-budget distance curriculum.

Shares the tested E6 PPO loss/GAE; separate collector and checkpoint identity.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import random
import time
import numpy as np
import torch
import yaml
from core.checkpoint import save_checkpoint,latest_checkpoint_path,load_checkpoint,apply_rng_state
from core.file_io import atomic_write_json
from scripts.train_episode_credit import make_model,episode_targets,update_policy
from scripts.e7_collector import initialize_worker,collect_batch,ALL_SCENARIOS
from scripts.run_curriculum_experiment import sha

SOURCE=Path('runs/e6_credit_seed1/credit/checkpoint_gs262279.pt')

def train_arm(root, arm, args, budget, smoke=False):
    run=Path('runs')/root.name/arm
    run.mkdir(parents=True,exist_ok=True)
    enabled=True
    assert arm in ('control','curriculum')
    torch.set_num_threads(1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')
    model=make_model().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.ppo.learning_rate,eps=1e-5)
    steps=iteration=updates=episodes_total=0
    next_ids=list(range(4)); recent=deque(maxlen=100)
    scenario_totals={s:dict(episodes=0,steps=0,goals=0,goal_credits=0,assist_credits=0,bonus=0.) for s in ALL_SCENARIOS}
    elapsed_before=0.
    checkpoint=latest_checkpoint_path(run)
    if checkpoint:
        saved=load_checkpoint(checkpoint)
        state=saved['algorithm']
        assert state['trainer']=='approach_curriculum_v1' and state['credit_enabled']==enabled and state['arm']==arm
        model.load_state_dict(state['agent_state_dict']); optimizer.load_state_dict(state['optimizer_state_dict'])
        steps=saved['global_step']; iteration=state['last_iteration']; updates=state['num_updates']
        episodes_total=state['global_ep_counter']; next_ids=state['next_episode_ids']
        recent=deque(state['recent'],maxlen=100); scenario_totals=state['scenario_totals']
        elapsed_before=state['elapsed_seconds']
        apply_rng_state(saved['rng'],device.type=='cuda')
        print(f'Resuming {arm} at {steps}, update {iteration}, next episodes {next_ids}',flush=True)
    else:
        source=load_checkpoint(SOURCE)
        model.load_state_dict(source['algorithm']['agent_state_dict'])
        optimizer.load_state_dict(source['algorithm']['optimizer_state_dict'])
        atomic_write_json(run/'initialization.json',dict(source=SOURCE.as_posix(),sha256=sha(SOURCE),source_steps=source['global_step'],copied=['actor','critic','Adam'],fresh_training_seed=args.seed))
        args.exp_name=f'{root.name}_{arm}'
        (run/'config.yml').write_text(yaml.safe_dump(asdict(args),sort_keys=False),encoding='utf-8')
        atomic_write_json(run/'collector.json',dict(trainer='approach_curriculum_v1',scenarios=ALL_SCENARIOS,
            workers=4,minimum_steps_per_worker=32 if smoke else 256,complete_episodes=True,credit_enabled=enabled,
            goal_bonus=.2,assist_bonus=.2,budget=budget,seed=args.seed,device=str(device)))
    started=time.monotonic(); last_save=started; saved_step=steps

    def status(state):
        atomic_write_json(run/'status.json',dict(state=state,global_step=steps,env_steps=steps,total_timesteps=budget,
            iteration=iteration,updated_at=datetime.now(timezone.utc).isoformat(),
            checkpoint=latest_checkpoint_path(run).name if latest_checkpoint_path(run) else None))
        atomic_write_json(root/'experiment_status.json',dict(state=state,arm=arm,active_run=run.as_posix(),
            arm_steps=steps,arm_budget=budget,phase=min(2,steps*3//budget)+1,scenario='legacy' if arm=='control' else ('e7_near','e7_mid','e7_far')[min(2,steps*3//budget)],updated_at=datetime.now(timezone.utc).isoformat()))

    def save():
        nonlocal last_save,saved_step
        path=save_checkpoint(run,steps,dict(trainer='approach_curriculum_v1',credit_enabled=enabled,arm=arm,
            agent_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
            last_iteration=iteration,num_updates=updates,env_steps=steps,global_ep_counter=episodes_total,
            next_episode_ids=next_ids,recent=list(recent),scenario_totals=scenario_totals,
            elapsed_seconds=elapsed_before+time.monotonic()-started),5)
        last_save=time.monotonic(); saved_step=steps
        print(f'Checkpoint: {path}',flush=True)

    if checkpoint is None:
        save()
    status('running')
    try:
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=initialize_worker) as pool:
            while steps<budget:
                if (root/'STOP').exists():
                    save(); status('paused'); return run,False
                weights={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
                minimum=32 if smoke else 256
                phase=min(2,steps*3//budget)
                futures=[pool.submit(collect_batch,weights,i,4,700000+args.seed,minimum,arm,phase) for i in next_ids]
                gathered=[f.result() for f in futures]
                all_episodes=[ep for episodes,_ in gathered for ep in episodes]
                next_ids=[next_id for _,next_id in gathered]
                arrays=[[] for _ in range(6)]
                diagnostics=[]
                for ep in all_episodes:
                    adv,returns,credit=episode_targets(ep,enabled,args.ppo.gamma,args.ppo.gae_lambda)
                    for target,values in zip(arrays,(ep['observations'],ep['actions'],ep['logprobs'],ep['values'],adv,returns)):
                        target.append(values)
                    score=float(ep['rewards'].sum()); length=len(ep['rewards'])
                    diagnostic=dict(episode_id=ep['episode_id'],seed=ep['seed'],scenario=ep['scenario'],steps=length,
                                    score=score,phase=phase+1,behavior=ep['diagnostic'],**credit)
                    diagnostics.append(diagnostic)
                    recent.append(dict(score=score,bonus=credit['applied_bonus'],progress=ep['diagnostic']['max_owned_progress'],forward=ep['diagnostic']['owned_forward_distance'],advanced=sum(c['advanced'] for c in ep['diagnostic']['shot_contacts']),contacts=len(ep['diagnostic']['shot_contacts'])))
                    totals=scenario_totals[ep['scenario']]
                    totals['episodes']+=1; totals['steps']+=length; totals['goals']+=int(score>0)
                    totals['goal_credits']+=credit['goal_credits']; totals['assist_credits']+=credit['assist_credits']
                    totals['bonus']+=credit['applied_bonus']
                batch=[np.concatenate(a) for a in arrays]
                optimizer.param_groups[0]['lr']=args.ppo.learning_rate*max(0.,1.-steps/budget)
                metrics=update_policy(model,optimizer,batch,args.ppo,device)
                steps+=len(batch[1]); iteration+=1; updates+=metrics.pop('updates'); episodes_total+=len(all_episodes)
                elapsed=elapsed_before+time.monotonic()-started
                metrics.update(global_step=steps,env_steps=steps,iteration=iteration,elapsed_seconds=elapsed,
                    timestamp=datetime.now(timezone.utc).isoformat(),**{
                    'charts/SPS':steps/max(elapsed,1.),
                    'curriculum/phase':phase+1,
                    'approach/progress_mean_last100':float(np.mean([r['progress'] for r in recent])),
                    'approach/forward_mean_last100':float(np.mean([r['forward'] for r in recent])),
                    'approach/advanced_contact_fraction_last100':sum(r['advanced'] for r in recent)/max(1,sum(r['contacts'] for r in recent)),'charts/learning_rate':optimizer.param_groups[0]['lr'],
                    'charts/num_episodes':episodes_total,'charts/num_updates':updates,
                    'charts/episodic_return_mean_last100':float(np.mean([r['score']+r['bonus'] for r in recent])),
                    'football/scoring_mean_last100':float(np.mean([r['score'] for r in recent])),
                    'credit/bonus_mean_last100':float(np.mean([r['bonus'] for r in recent])),
                    'credit/goal_events':sum(t['goal_credits'] for t in scenario_totals.values()),
                    'credit/assist_events':sum(t['assist_credits'] for t in scenario_totals.values())})
                with (run/'metrics.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(metrics)+'\n')
                (run/'batches').mkdir(exist_ok=True)
                atomic_write_json(run/'batches'/f'{iteration:06d}.json',dict(global_step=steps,episodes=diagnostics))
                atomic_write_json(run/'scenario_totals.json',scenario_totals)
                if steps-saved_step>=16384 or time.monotonic()-last_save>=300 or steps>=budget or (root/'STOP').exists():
                    save()
                status('running')
                print(f'{arm} {steps}/{budget}; goals credited={metrics["credit/goal_events"]}; assists={metrics["credit/assist_events"]}',flush=True)
        save(); status('completed')
        return run,True
    except BaseException:
        status('failed')
        raise
