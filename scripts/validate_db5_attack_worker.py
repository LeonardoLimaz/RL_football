"""Full-game paired collector check against direct raw-engine reward computation."""
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from core.db5_attack_reward import shaping_reward
from core.db5_encoder import encode_raw
from core.file_io import atomic_write_json
from scripts.db5_attack_runtime import worker
from scripts.train_db5_attack import receive, REFERENCE


def main():
    from envs.custom_envs.gfootball import GFootballEnv
    torch.set_num_threads(1)
    rng=np.random.default_rng(917); action_rng=np.random.default_rng(918)
    def seed():
        rng.choice([REFERENCE],p=[1.]); return int(rng.integers(2**31-1))
    ctx=mp.get_context('spawn'); handles=[]
    env=GFootballEnv('5_vs_5',rewards='scoring',controlled_players=4,opponent=REFERENCE)
    env.reset(seed=seed()); features=encode_raw(env.raw_observations())
    totals={'control':0.,'attack':0.}; nonzero=0; episodes=0
    try:
        for arm in ('control','attack'):
            parent,child=ctx.Pipe(); process=ctx.Process(target=worker,args=(child,917,None,arm))
            process.start(); child.close(); parent.send(('init',[(REFERENCE,1.)]))
            np.testing.assert_array_equal(receive(parent),features)
            handles.append((arm,parent,process))
        for step in range(3100):
            raw=env.raw_observations()[0]
            before=dict(ball=list(raw['ball']),ball_owned_team=int(raw['ball_owned_team']),game_mode=int(raw['game_mode']))
            actions=[5 if action_rng.random()<.8 else int(action_rng.choice(np.flatnonzero(row[:19]))) for row in features]
            for _,pipe,_ in handles: pipe.send(('step',actions))
            _,reward,terminated,truncated,_=env.step(actions); done=terminated or truncated
            bonus=shaping_reward(before,env.raw_observations()[0],done)
            nonzero+=int(abs(bonus)>1e-8)
            if done: env.reset(seed=seed()); episodes+=1
            features=encode_raw(env.raw_observations())
            for arm,pipe,_ in handles:
                actual_features,actual_reward,actual_done,record=receive(pipe)
                np.testing.assert_array_equal(actual_features,features)
                assert actual_done==done
                assert abs(actual_reward-(5*reward+(bonus if arm=='attack' else 0)))<1e-6
                totals[arm]+=actual_reward
                if done: assert abs(record['shaping_sum']-(totals['attack']-totals['control']))<1e-5 if arm=='attack' else record['shaping_sum']==0
        assert episodes==1 and nonzero>0
        out=Path('results/e9_preflight'); out.mkdir(parents=True,exist_ok=True)
        atomic_write_json(out/'paired_worker.json',dict(passed=True,steps=3100,episodes=episodes,
            transitions_with_nonzero_shaping=nonzero,total_rewards=totals,
            checks=['identical physical trajectories in both arms','reward equals independent raw-state formula',
                    'terminal correction','automatic reset','shaping component recorded separately']))
        print('Paired full-game worker validation PASS',flush=True)
    finally:
        env.close()
        for _,pipe,process in handles:
            pipe.send(('close',None)); process.join(timeout=5)
            if process.is_alive(): process.terminate(); process.join(timeout=3)
            pipe.close()


if __name__=='__main__': main()
