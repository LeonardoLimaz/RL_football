"""Record one full diagnostic match using the official arena runner.

These instrumented matches are qualitative diagnostics, separate from tournament
scores and inference speed measurements. Observations are in our agent's frame.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arena.agents import BaseAgent, RemoteAgent, make_agent
from arena.match import play_match


class ObservedAgent(BaseAgent):
    def __init__(self, inner, stream):
        self.inner, self.stream = inner, stream
        self.name = inner.name
        self.controlled_players = inner.controlled_players
        self.counts = Counter()
        self.steps = 0

    def reset(self):
        self.inner.reset()

    def act(self, observations):
        actions = self.inner.act(observations)
        obs = observations[0]
        active = int(obs['active'])
        owner = int(obs['ball_owned_team'])
        has_ball = owner == 0 and int(obs['ball_owned_player']) == active
        position = np.asarray(obs['left_team'][active])
        direction = np.asarray(obs['left_team_direction'][active])
        distance = float(np.linalg.norm(position - np.asarray(obs['ball'])[:2]))
        row = dict(step=self.steps, action=int(actions[0]), active=active,
                   position=position.tolist(), direction=direction.tolist(),
                   ball=np.asarray(obs['ball']).tolist(), owner=owner,
                   ball_owned_player=int(obs['ball_owned_player']),
                   controlled_has_ball=has_ball, distance_to_ball=distance,
                   game_mode=int(obs['game_mode']), score=list(map(int, obs['score'])))
        self.stream.write(json.dumps(row) + '\n')
        self.steps += 1
        self.counts[f'owner_{owner}'] += 1
        self.counts['controlled_has_ball'] += int(has_ball)
        self.counts['controlled_nearly_stationary'] += int(np.linalg.norm(direction) < 0.001)
        self.counts['shot_requests'] += int(actions[0] == 12)
        self.counts['shot_requests_with_ball'] += int(actions[0] == 12 and has_ball)
        self.counts['pass_requests'] += int(actions[0] in (9, 10, 11))
        self.counts['pass_requests_with_ball'] += int(actions[0] in (9, 10, 11) and has_ball)
        return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('submission', type=Path)
    parser.add_argument('--opponent', choices=['random', 'builtin'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'trajectory.jsonl').open('w', encoding='utf-8') as stream:
        with RemoteAgent(args.submission) as policy, make_agent(args.opponent, seed=args.seed) as opponent:
            observed = ObservedAgent(policy, stream)
            result = play_match(observed, opponent, seed=args.seed, video_path=args.video)
            payload = dict(match=asdict(result), diagnostic=dict(observed.counts),
                           note='Our agent plays left; instrumented match, excluded from tournament statistics.')
            (args.out / 'summary.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
            print(json.dumps(payload, indent=2), flush=True)
            if result.forfeit:
                raise SystemExit(1)


if __name__ == '__main__':
    main()
