"""D4: raw before/after transitions, scripted controls and frozen policies.

Diagnostic fixtures only, never included in performance estimates or PPO data.
Every completed trajectory is durable; incomplete episodes restart on resume.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arena.match import _make_engine
from arena.agents import RemoteAgent
from core.file_io import atomic_write_json, replace_with_retry
from scripts.run_curriculum_experiment import experiment_lock

FIELDS = ('active', 'ball', 'ball_direction', 'ball_owned_team', 'ball_owned_player',
          'game_mode', 'score', 'steps_left', 'left_team', 'right_team', 'sticky_actions')


def snapshot(raw):
    return {k: raw[k].tolist() if hasattr(raw[k], 'tolist') else raw[k] for k in FIELDS}


def direction(delta):
    directions = np.array([[-1, 0], [-1, -1], [0, -1], [1, -1],
                           [1, 0], [1, 1], [0, 1], [-1, 1]], dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    return int((directions @ delta).argmax())+1


class Scripted:
    def __init__(self, kind):
        self.kind = kind
        self.aimed_player = None

    def act(self, raw):
        if self.kind == 'idle':
            return 0
        if self.kind == 'shoot':
            return 12
        player = int(raw['active'])
        owns = raw['ball_owned_team'] == 0 and raw['ball_owned_player'] == player
        pos = np.asarray(raw['left_team'][player])
        if owns:
            if self.kind == 'pass_then_shoot' and player == 1:
                return 12
            if self.kind == 'scripted' and raw['ball'][0] > .65 and abs(raw['ball'][1]) < .2:
                return 12
            targets = [(i, np.asarray(p)) for i, p in enumerate(raw['left_team']) if i not in (0, player)]
            if targets:
                target = min(targets, key=lambda x: np.linalg.norm(x[1]-pos))[1]
                if self.aimed_player != player:
                    self.aimed_player = player
                    return direction(target-pos)
                self.aimed_player = None
                return 11
        else:
            self.aimed_player = None
        return direction(np.asarray(raw['ball'][:2])-pos)


def cases():
    rows = []
    for seed in (17, 29, 43):
        for name, scenario, policy, limit in [
            ('close_shoot', 'academy_empty_goal_close', 'shoot', 200),
            ('close_idle', 'academy_empty_goal_close', 'idle', 200),
            ('pass_script', 'academy_pass_and_shoot_with_keeper', 'pass_then_shoot', 400),
            ('pass_idle', 'academy_pass_and_shoot_with_keeper', 'idle', 400),
            ('match_script', '5_vs_5', 'scripted', 3001),
            ('match_E4', '5_vs_5', 'submissions/e4_observation_seed1_features', 3001),
            ('match_sample', '5_vs_5', 'submissions/d3_e4_selection/sampling', 3001),
        ]:
            for side in ('left', 'right') if scenario == '5_vs_5' else ('left',):
                rows.append(dict(id=f'{name}_{side}_{seed}', scenario=scenario, policy=policy,
                                 seed=seed, side=side, limit=limit))
    return rows


def collect(case, root):
    target = root/(case['id']+'.jsonl')
    summary = root/(case['id']+'.json')
    if summary.exists():
        assert hashlib.sha256(target.read_bytes()).hexdigest() == json.loads(summary.read_text())['sha256']
        return
    left = case['side'] == 'left'
    env = _make_engine(int(left), int(not left), case['seed'], case['scenario'], False, None)
    handle = RemoteAgent(Path(case['policy'])) if case['policy'].startswith('submissions/') else None
    script = Scripted(case['policy']) if handle is None else None
    partial = target.with_suffix('.partial.jsonl')
    done = False
    try:
        raw = env.reset()[0]
        if handle:
            handle.reset()
        with partial.open('w', encoding='utf-8') as stream:
            for step in range(case['limit']):
                action = int(handle.act([raw])[0]) if handle else script.act(raw)
                before = snapshot(raw)
                obs, _, done, _ = env.step([action])
                raw = obs[0]
                row = dict(step=step, action=action, before=before, after=snapshot(raw), done=bool(done))
                stream.write(json.dumps(row)+'\n')
                if done:
                    break
        replace_with_retry(partial, target)
        atomic_write_json(summary, dict(case, steps=step+1, score=list(map(int, raw['score'])),
             terminated=bool(done), sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        print(f"{case['id']}: {step+1} steps, score={raw['score']}", flush=True)
    finally:
        env.close()
        if handle:
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/d4_event_validation'))
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(cases=cases(), collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                note='Diagnostic fixtures; one controlled player, builtin opponent, raw team-relative observations')
    with experiment_lock(root):
        if (root/'plan.json').exists():
            assert json.loads((root/'plan.json').read_text()) == plan
        else:
            atomic_write_json(root/'plan.json', plan)
        for case in plan['cases']:
            if (root/'STOP').exists():
                (root/'STOP').unlink()
                atomic_write_json(root/'status.json', dict(state='paused'))
                return
            atomic_write_json(root/'status.json', dict(state='collecting', case=case['id']))
            collect(case, root)
        atomic_write_json(root/'status.json', dict(state='completed', trajectories=len(plan['cases'])))


if __name__ == '__main__':
    main()
