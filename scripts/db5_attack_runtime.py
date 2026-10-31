"""E9 collector, forked from frozen E8; only reward/diagnostic additions."""
import traceback
import numpy as np
import torch
from core.db5_encoder import encode_raw
from core.db5_attack_reward import shaping_reward


def evaluate_match(task):
    """Arena game plus possession/opportunity counters, with no reward shaping."""
    from arena.agents import make_agent, InProcessAgent
    from arena.match import play_match
    from dataclasses import asdict
    torch.set_num_threads(1)
    candidate, opponent, seed, side = task
    class ObservedAgent(InProcessAgent):
        def __init__(self, path):
            super().__init__(path)
            self.counters = dict(owned_steps=0, advanced_owned_steps=0, pass_opportunities=0,
                                 shot_opportunities=0, owned_pass_commands=0, owned_shot_commands=0)
        def act(self, raw):
            actions = super().act(raw)
            features = encode_raw(raw)
            for i, (o, action) in enumerate(zip(raw, actions)):
                if o['ball_owned_team'] == 0 and o['ball_owned_player'] == o['active']:
                    c=self.counters; c['owned_steps']+=1
                    c['advanced_owned_steps']+=int(o['ball'][0]>=.64 and abs(o['ball'][1])<=.27)
                    c['pass_opportunities']+=int(features[i,9:12].sum()>0)
                    c['shot_opportunities']+=int(features[i,12]>0)
                    c['owned_pass_commands']+=int(action in (9,10,11))
                    c['owned_shot_commands']+=int(action==12)
            return actions
    a=ObservedAgent(candidate)
    b=make_agent(opponent,seed=seed+17) if opponent in ('builtin','random') else InProcessAgent(opponent)
    try:
        result=play_match(a,b,seed=seed) if side=='left' else play_match(b,a,seed=seed)
        if result.forfeit: raise RuntimeError(result.summary())
        record=asdict(result)
        record.update(candidate=candidate,opponent=opponent,candidate_side=side,football_counters=a.counters,
            goals_for=result.goals_left if side=='left' else result.goals_right,
            goals_against=result.goals_right if side=='left' else result.goals_left)
        return record
    finally:
        a.close(); b.close()

def worker(connection, seed, saved=None, arm='control'):
    """One engine per process. Restart partial matches on resume, preserving RNG stream."""
    torch.set_num_threads(1)
    from envs.custom_envs.gfootball import GFootballEnv
    rng = np.random.default_rng(seed)
    episodes = 0
    if saved:
        rng.bit_generator.state = saved['rng']
        episodes = saved['episodes']
    env = None
    pool = None
    current = None
    counters = None
    try:
        def reset():
            nonlocal env, episodes, current, counters
            choices, probabilities = zip(*pool)
            current = str(rng.choice(choices, p=probabilities))
            if env is None:
                env = GFootballEnv('5_vs_5', rewards='scoring', controlled_players=4, opponent=current)
            else:
                env.set_opponent(current)
            env.reset(seed=int(rng.integers(2**31 - 1)))
            episodes += 1
            counters = dict(steps=0, own_possession=0, advanced_possession=0,
                            owned_pass_requests=0, owned_shot_requests=0, owned_left=0,
                            shaping_sum=0.0, possession_gains=0, possession_losses=0)
            return encode_raw(env.raw_observations())
        while True:
            command, payload = connection.recv()
            if command == 'init':
                pool = payload
                connection.send(reset())
            elif command == 'pool':
                pool = payload
                connection.send(True)
            elif command == 'state':
                connection.send(dict(rng=rng.bit_generator.state, episodes=episodes,
                                     abandoned_partial_steps=counters['steps']))
            elif command == 'step':
                raw = env.raw_observations()
                counters['steps'] += 1
                for obs, action in zip(raw, payload):
                    owned = obs['ball_owned_team'] == 0 and obs['ball_owned_player'] == obs['active']
                    if owned:
                        counters['own_possession'] += 1
                        counters['advanced_possession'] += int(obs['ball'][0] >= 0.6 and abs(obs['ball'][1]) <= 0.27)
                        counters['owned_pass_requests'] += int(action in (9, 10, 11))
                        counters['owned_shot_requests'] += int(action == 12)
                        counters['owned_left'] += int(action == 1)
                _, reward, terminated, truncated, _ = env.step(payload)
                done = terminated or truncated
                after = env.raw_observations()[0]
                bonus = shaping_reward(raw[0], after, done) if arm == 'attack' else 0.0
                counters['shaping_sum'] += bonus
                counters['possession_gains'] += int(raw[0]['ball_owned_team'] != 0 and after['ball_owned_team'] == 0)
                counters['possession_losses'] += int(raw[0]['ball_owned_team'] == 0 and after['ball_owned_team'] != 0)
                record = None
                if done:
                    score = [int(v) for v in env.raw_observations()[0]['score']]
                    record = dict(counters, score=score, opponent=current, episode=episodes)
                    features = reset()
                else:
                    features = encode_raw(env.raw_observations())
                connection.send((features, reward * 5.0 + bonus, done, record))
            elif command == 'close':
                break
            else:
                raise ValueError(command)
    except BaseException:
        connection.send({'error': traceback.format_exc()})
    finally:
        if env is not None:
            env.close()
        connection.close()


