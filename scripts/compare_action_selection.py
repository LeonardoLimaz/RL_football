"""D1 paired evaluation: ten environment seeds, both sides, three sampling seeds.

All matches use arena RemoteAgent and play_match, with official timeouts.
The schedule and submission hashes are persisted BEFORE games; reruns resume.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def make_schedule(seed_start=2026102500):
    tasks=[]
    for seed_index in range(10):
        for opponent in ('random','builtin'):
            for side in ('left','right'):
                for repeat in (-1,0,1,2):
                    mode='argmax' if repeat == -1 else 'sampling'
                    task=dict(env_seed=seed_start+seed_index,opponent=opponent,side=side,
                              mode=mode,repeat=repeat,
                              action_seed=None if repeat == -1 else 710000+seed_index*10+repeat)
                    task['id']=f'{seed_index}-{opponent}-{side}-{mode}-{repeat}'
                    tasks.append(task)
    random.Random(24601).shuffle(tasks)
    return tasks


class BehaviorAgent:
    def __init__(self, inner):
        self.inner=inner
        self.name=inner.name
        self.controlled_players=inner.controlled_players
        self.counts=Counter()

    @property
    def act_seconds(self):
        return self.inner.act_seconds

    def reset(self):
        self.inner.reset()

    def act(self, observations):
        actions=self.inner.act(observations)
        obs=observations[0]
        has_ball=int(obs['ball_owned_team'])==0 and int(obs['ball_owned_player'])==int(obs['active'])
        action=actions[0]
        self.counts['steps']+=1
        self.counts['controlled_has_ball']+=int(has_ball)
        self.counts['shot_requests']+=int(action==12)
        self.counts['shot_with_ball']+=int(action==12 and has_ball)
        self.counts['pass_requests']+=int(action in (9,10,11))
        self.counts['pass_with_ball']+=int(action in (9,10,11) and has_ball)
        return actions


class ProbabilityAgent(BehaviorAgent):
    """Read-only probabilities on visited states; no changes to the actions."""
    def __init__(self, inner, folder):
        super().__init__(inner)
        import torch
        import yaml
        torch.set_num_threads(1)
        self.actor = torch.jit.load(str(folder/'weights/actor.pt')).eval()
        self.enhanced = yaml.safe_load((folder/'weights/config.yml').read_text())['env_kwargs'].get('features') == 'enhanced139'

    def act(self, observations):
        import numpy as np
        import torch
        from core.football_features import encode_observations
        from gfootball.env.wrappers import Simple115StateWrapper
        x = encode_observations(observations) if self.enhanced else Simple115StateWrapper.convert_observation(observations, True)
        with torch.no_grad():
            p = self.actor(torch.as_tensor(x, dtype=torch.float32)).softmax(-1)[0].numpy()
        raw = observations[0]
        owns = raw['ball_owned_team'] == 0 and raw['ball_owned_player'] == raw['active']
        near = np.linalg.norm(np.asarray(raw['ball'][:2])-np.asarray(raw['left_team'][raw['active']])) <= .05
        shooting_zone = raw['ball'][0] >= .64 and abs(raw['ball'][1]) <= .27
        for label, condition in [('possession', owns), ('near_ball', near), ('possession_shooting_zone', owns and shooting_zone)]:
            if condition:
                self.counts[label+'_states'] += 1
                self.counts[label+'_shot_probability_sum'] += float(p[12])
                self.counts[label+'_pass_probability_sum'] += float(p[9:12].sum())
        return super().act(observations)


def play_task(task, submissions, probabilities=False):
    from arena.agents import RemoteAgent, make_agent
    from arena.match import play_match
    os.environ['D1_ACTION_SEED']=str(task['action_seed'] or 0)
    folder=Path(submissions)/task['mode']
    with RemoteAgent(folder,stderr=subprocess.DEVNULL) as inner, \
            make_agent(task['opponent'],seed=task['env_seed']) as opponent:
        policy=ProbabilityAgent(inner, folder) if probabilities else BehaviorAgent(inner)
        left,right=(policy,opponent) if task['side']=='left' else (opponent,policy)
        result=play_match(left,right,seed=task['env_seed'])
        row=dict(task,match=asdict(result),behavior=dict(policy.counts))
        row['goals_for'],row['goals_against']=(result.goals_left,result.goals_right) if task['side']=='left' else (result.goals_right,result.goals_left)
        return row


def fingerprints(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for mode in ('argmax','sampling') for p in sorted((root/mode).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submissions',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed-start',type=int,default=2026102500)
    parser.add_argument('--probabilities',action='store_true')
    parser.add_argument('--stop-file',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    schedule=dict(tasks=make_schedule(args.seed_start),submission_hashes=fingerprints(args.submissions),
                  note='Development diagnostic; same env seeds/opponent seeds across modes. Sampling repeats are not independent training runs.')
    if args.probabilities:
        schedule['probabilities'] = 'Conditional on visited states; correlated frames, not independent replicates; instrumented timing'
    schedule_path=args.out/'schedule.json'
    if schedule_path.exists():
        assert json.loads(schedule_path.read_text())==schedule,'Schedule or policy changed: use a new output folder'
    else:
        schedule_path.write_text(json.dumps(schedule,indent=2),encoding='utf-8')
    log_path=args.out/'matches.jsonl'
    existing=[json.loads(line) for line in log_path.read_text().splitlines()] if log_path.exists() else []
    done={row['id'] for row in existing}
    assert len(done)==len(existing),'Duplicate results'
    assert done <= {t['id'] for t in schedule['tasks']}
    tasks=[t for t in schedule['tasks'] if t['id'] not in done]
    print(f'{len(tasks)} matches remaining; {len(done)} already saved; {args.workers} workers',flush=True)
    with log_path.open('a',encoding='utf-8') as stream, ProcessPoolExecutor(
            max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending=iter(tasks)
        def stopping():
            return args.stop_file is not None and args.stop_file.exists()
        futures=set()
        for _ in range(args.workers):
            task=next(pending,None)
            if task is not None and not stopping():
                futures.add(pool.submit(play_task,task,str(args.submissions),args.probabilities))
        completed=len(done)
        while futures:
            finished,futures=wait(futures,return_when=FIRST_COMPLETED)
            for future in finished:
                row=future.result()
                stream.write(json.dumps(row)+'\n'); stream.flush()
                completed+=1
                print(f"[{completed}/160] {row['id']}: {row['goals_for']}-{row['goals_against']} forfeit={row['match']['forfeit']!r}",flush=True)
                if not stopping():
                    task=next(pending,None)
                    if task is not None:
                        futures.add(pool.submit(play_task,task,str(args.submissions),args.probabilities))
    print('Completed.' if completed==160 else 'Paused.',flush=True)


if __name__=='__main__':
    main()
