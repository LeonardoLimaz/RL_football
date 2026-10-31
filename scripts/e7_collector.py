"""Complete-episode E7 collector and diagnostic measurements (no extra reward)."""
import numpy as np
import torch
from core.football_events_v2 import FootballEventTrackerV2
from scripts.train_episode_credit import make_model,SCENARIOS

APPROACH=('e7_near','e7_mid','e7_far')
ALL_SCENARIOS=SCENARIOS+APPROACH
COLLECTOR=None


def initialize_worker():
    global COLLECTOR
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures(); torch.set_num_threads(1)
    COLLECTOR=(make_model().eval(),{})


def choose_scenario(episode_seed,arm,phase):
    rng=np.random.default_rng(episode_seed)
    legacy=SCENARIOS[int(rng.integers(len(SCENARIOS)))]
    return APPROACH[phase] if arm=='curriculum' and rng.random()>=.25 else legacy


def collect_batch(weights,episode_id,stride,seed,minimum_steps,arm='control',phase=0,
                  deterministic=False,single=False,scenario_override=None):
    from envs.custom_envs.gfootball import GFootballEnv
    model,envs=COLLECTOR
    model.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    episodes=[]; steps=0
    while steps<minimum_steps:
        episode_seed=seed+episode_id
        scenario=scenario_override or choose_scenario(episode_seed,arm,phase)
        if scenario not in envs: envs[scenario]=GFootballEnv(scenario,features='enhanced139',rewards='scoring')
        env=envs[scenario]; torch.manual_seed(episode_seed); obs,_=env.reset(seed=episode_seed)
        tracker=FootballEventTrackerV2()
        observations=[]; actions=[]; logprobs=[]; values=[]; rewards=[]; players=[]; events=[]
        initial=env.raw_observations()[0]
        diag=dict(start_ball=list(map(float,initial['ball'])),max_owned_x=None,owned_forward_distance=0.,
                  owned_steps=0,shot_with_ball=0,shot_requests=0,opponent_recoveries=0,shot_contacts=[])
        while True:
            raw=env.raw_observations()[0]
            before={k:np.array(v).copy() if isinstance(v,(list,np.ndarray)) else v for k,v in raw.items()}
            with torch.no_grad():
                action,logp,_,value=model.get_action_and_value(torch.as_tensor(obs)[None],deterministic=deterministic)
            a=int(action.item()); player=int(before['active'])
            observations.append(obs.copy()); actions.append(a); players.append(player)
            logprobs.append(float(logp.item())); values.append(float(value.item()))
            obs,reward,terminated,truncated,_=env.step(a); after=env.raw_observations()[0]
            owned=before['ball_owned_team']==0 and before['ball_owned_player']==player
            diag['owned_steps']+=int(owned); diag['shot_with_ball']+=int(owned and a==12); diag['shot_requests']+=int(a==12)
            if owned:
                diag['max_owned_x']=max(diag['max_owned_x'] if diag['max_owned_x'] is not None else -1.,float(before['ball'][0]))
                if after['ball_owned_team']==0 and after['ball_owned_player']==player:
                    diag['owned_forward_distance']+=max(0.,float(after['ball'][0]-before['ball'][0]))
            diag['opponent_recoveries']+=int(before['ball_owned_team']!=1 and after['ball_owned_team']==1)
            emitted=tracker.transition(before,a,after,len(rewards),terminated or truncated); events.extend(emitted)
            for e in emitted:
                if e['kind']=='kick_candidate' and e['kick_kind']=='shot':
                    x,y=e['origin']; pos=np.asarray(before['left_team'][e['player']])
                    diag['shot_contacts'].append(dict(step=e['step'],x=x,y=y,ambiguous=e['ambiguous'],
                        advanced=bool(x>=.6 and abs(y)<=.2),nearest_opponent=float(np.linalg.norm(np.asarray(before['right_team'])-pos,axis=1).min())))
            rewards.append(float(reward))
            if len(rewards)>401: raise RuntimeError('Unexpected academy episode length')
            if terminated or truncated: break
        diag['max_owned_progress']=max(0.,diag['max_owned_x']-diag['start_ball'][0]) if diag['max_owned_x'] is not None else 0.
        with torch.no_grad():
            terminal_value=float(model.get_value(torch.as_tensor(obs)[None]).item()) if truncated and not terminated else 0.
        episodes.append(dict(episode_id=episode_id,seed=episode_seed,scenario=scenario,
            observations=np.asarray(observations,np.float32),actions=np.asarray(actions,np.int64),
            logprobs=np.asarray(logprobs,np.float32),values=np.asarray(values,np.float32),
            rewards=np.asarray(rewards,np.float32),players=players,events=events,diagnostic=diag,
            terminal_value=terminal_value,timeout=bool(truncated and not terminated)))
        steps+=len(rewards); episode_id+=stride
        if single: break
    return episodes,episode_id
