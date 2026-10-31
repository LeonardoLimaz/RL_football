"""E6 pilot: on-policy PPO using complete episodes for retrospective credit.

The two experimental arms share this collector/update code. Never resume these
checkpoints with train.py: the experiment runner restores episode counters too.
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
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import yaml

from algorithms.ppo import compute_gae, compute_clipped_policy_loss, approx_kl_and_clipfrac
from core.checkpoint import save_checkpoint, latest_checkpoint_path, load_checkpoint, apply_rng_state
from core.file_io import atomic_write_json
from core.football_events import FootballEventTracker
from core.football_credit import episode_credit
from networks.discrete_actor_critic import DiscreteActorCritic

SCENARIOS = ('academy_empty_goal_close', 'd4_pass_empty', 'academy_pass_and_shoot_with_keeper')
COLLECTOR = None


def make_model():
    stub=SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf,np.inf,(139,),dtype=np.float32),
                         single_action_space=gym.spaces.Discrete(19))
    return DiscreteActorCritic(stub,activation='Tanh',hidden_layers_size=256)


def initialize_worker():
    global COLLECTOR
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures()
    torch.set_num_threads(1)
    COLLECTOR = (make_model().eval(), {})


def collect_batch(weights, episode_id, stride, seed, minimum_steps, deterministic=False, single=False, scenario_override=None):
    from envs.custom_envs.gfootball import GFootballEnv
    model, envs = COLLECTOR
    model.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    episodes=[]
    steps=0
    while steps < minimum_steps:
        scenario = scenario_override or SCENARIOS[episode_id % len(SCENARIOS)]
        if scenario not in envs:
            envs[scenario]=GFootballEnv(scenario,features='enhanced139',rewards='scoring')
        env=envs[scenario]
        episode_seed=seed+10000+episode_id
        torch.manual_seed(episode_seed)
        obs,_=env.reset(seed=episode_seed)
        tracker=FootballEventTracker()
        observations=[]; actions=[]; logprobs=[]; values=[]; rewards=[]; players=[]; events=[]
        done=False
        while not done:
            raw=env.raw_observations()[0]
            # Copy because the simulator may reuse its arrays after step().
            before={k:np.array(v).copy() if isinstance(v,(list,np.ndarray)) else v for k,v in raw.items()}
            with torch.no_grad():
                action, logp, _, value = model.get_action_and_value(torch.as_tensor(obs)[None],deterministic=deterministic)
            a=int(action.item())
            observations.append(obs.copy()); actions.append(a); players.append(int(raw['active']))
            logprobs.append(float(logp.item())); values.append(float(value.item()))
            obs,reward,terminated,truncated,_=env.step(a)
            done=terminated or truncated
            events.extend(tracker.transition(before,a,env.raw_observations()[0],len(rewards),done))
            rewards.append(float(reward))
            if len(rewards)>401:
                raise RuntimeError('Unexpected academy episode length')
        with torch.no_grad():
            terminal_value=float(model.get_value(torch.as_tensor(obs)[None]).item()) if truncated and not terminated else 0.
        episodes.append(dict(episode_id=episode_id,seed=episode_seed,scenario=scenario,
            observations=np.asarray(observations,np.float32),actions=np.asarray(actions,np.int64),
            logprobs=np.asarray(logprobs,np.float32),values=np.asarray(values,np.float32),
            rewards=np.asarray(rewards,np.float32),players=players,events=events,
            terminal_value=terminal_value,timeout=bool(truncated and not terminated)))
        steps+=len(rewards)
        episode_id+=stride
        if single:
            break
    return episodes,episode_id


def episode_targets(episode, enabled, gamma=.99, gae_lambda=.95):
    rewards,credit=episode_credit(episode['rewards'],episode['actions'],episode['players'],episode['events'],enabled)
    # Bootstrap only time limits, before computing GAE. No following episode leaks in.
    if episode['timeout']:
        rewards[-1]+=gamma*episode['terminal_value']
    values=torch.as_tensor(episode['values'])[:,None]
    advantages,returns=compute_gae(torch.as_tensor(rewards)[:,None],values,torch.zeros_like(values),
                                   torch.zeros(1),torch.ones(1),gamma,gae_lambda)
    return advantages[:,0].numpy(),returns[:,0].numpy(),credit


def update_policy(model, optimizer, batch, cfg, device):
    obs,actions,oldlogp,oldvalues,advantages,returns=[torch.as_tensor(x,device=device) for x in batch]
    indices=np.arange(len(actions)); clips=[]
    for epoch in range(cfg.update_epochs):
        np.random.shuffle(indices)
        for selected in np.array_split(indices,cfg.num_minibatches):
            _,logp,entropy,value=model.get_action_and_value(obs[selected],actions[selected])
            kl,clip=approx_kl_and_clipfrac(logp,oldlogp[selected],cfg.clip_coef)
            clips.append(float(clip))
            adv=advantages[selected]
            if cfg.norm_adv:
                adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            pg=compute_clipped_policy_loss(logp,oldlogp[selected],adv,cfg.clip_coef)
            value=value.flatten()
            clipped=oldvalues[selected]+(value-oldvalues[selected]).clamp(-cfg.clip_coef,cfg.clip_coef)
            vl=.5*torch.maximum((value-returns[selected]).square(),(clipped-returns[selected]).square()).mean()
            ent=entropy.mean()
            loss=pg+cfg.vf_coef*vl-cfg.ent_coef*ent
            optimizer.zero_grad(); loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.max_grad_norm)
            if not torch.isfinite(loss) or not torch.isfinite(grad):
                raise FloatingPointError('Non-finite PPO update')
            optimizer.step()
        if cfg.target_kl is not None and kl>cfg.target_kl:
            break
    return {'losses/policy_loss':float(pg),'losses/value_loss':float(vl),'losses/entropy':float(ent),
            'losses/approx_kl':float(kl),'losses/clipfrac':float(np.mean(clips)),
            'updates':(epoch+1)*cfg.num_minibatches}


def train_arm(root, arm, args, budget, smoke=False):
    run=Path('runs')/root.name/arm
    run.mkdir(parents=True,exist_ok=True)
    enabled=arm=='credit'
    torch.set_num_threads(1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')
    model=make_model().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.ppo.learning_rate,eps=1e-5)
    steps=iteration=updates=episodes_total=0
    next_ids=list(range(4)); recent=deque(maxlen=100)
    scenario_totals={s:dict(episodes=0,steps=0,goals=0,goal_credits=0,assist_credits=0,bonus=0.) for s in SCENARIOS}
    elapsed_before=0.
    checkpoint=latest_checkpoint_path(run)
    if checkpoint:
        saved=load_checkpoint(checkpoint)
        state=saved['algorithm']
        assert state['trainer']=='episode_credit_v1' and state['credit_enabled']==enabled
        model.load_state_dict(state['agent_state_dict']); optimizer.load_state_dict(state['optimizer_state_dict'])
        steps=saved['global_step']; iteration=state['last_iteration']; updates=state['num_updates']
        episodes_total=state['global_ep_counter']; next_ids=state['next_episode_ids']
        recent=deque(state['recent'],maxlen=100); scenario_totals=state['scenario_totals']
        elapsed_before=state['elapsed_seconds']
        apply_rng_state(saved['rng'],device.type=='cuda')
        print(f'Resuming {arm} at {steps}, update {iteration}, next episodes {next_ids}',flush=True)
    else:
        args.exp_name=f'{root.name}_{arm}'
        (run/'config.yml').write_text(yaml.safe_dump(asdict(args),sort_keys=False),encoding='utf-8')
        atomic_write_json(run/'collector.json',dict(trainer='episode_credit_v1',scenarios=SCENARIOS,
            workers=4,minimum_steps_per_worker=32 if smoke else 256,complete_episodes=True,credit_enabled=enabled,
            goal_bonus=.2,assist_bonus=.2,budget=budget,seed=args.seed,device=str(device)))
    started=time.monotonic(); last_save=started; saved_step=steps

    def status(state):
        atomic_write_json(run/'status.json',dict(state=state,global_step=steps,env_steps=steps,total_timesteps=budget,
            iteration=iteration,updated_at=datetime.now(timezone.utc).isoformat(),
            checkpoint=latest_checkpoint_path(run).name if latest_checkpoint_path(run) else None))
        atomic_write_json(root/'experiment_status.json',dict(state=state,arm=arm,active_run=run.as_posix(),
            arm_steps=steps,arm_budget=budget,phase=1,scenario='mixed_academies',updated_at=datetime.now(timezone.utc).isoformat()))

    def save():
        nonlocal last_save,saved_step
        path=save_checkpoint(run,steps,dict(trainer='episode_credit_v1',credit_enabled=enabled,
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
                futures=[pool.submit(collect_batch,weights,i,4,args.seed,minimum) for i in next_ids]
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
                                    score=score,**credit)
                    diagnostics.append(diagnostic)
                    recent.append(dict(score=score,bonus=credit['applied_bonus']))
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
                    'charts/SPS':steps/max(elapsed,1.),'charts/learning_rate':optimizer.param_groups[0]['lr'],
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
