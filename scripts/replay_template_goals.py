"""Replay the opponent-study validation matches and save candidate-oriented tracking data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import play_match
from scripts.evaluate_population import fingerprint


RUN = Path('runs/opponent-study/seed167/mixed')
OUT = RUN.parent / 'template-diagnosis'
KEYS = ('score', 'game_mode', 'ball', 'ball_owned_team', 'ball_owned_player',
        'left_team', 'right_team', 'left_team_roles', 'right_team_roles', 'left_team_direction')


def replay(record_path):
    row = json.loads(record_path.read_text())
    torch.set_num_threads(1)
    frames = []

    class Tracked(InProcessAgent):
        def act(self, raw):
            actions = super().act(raw)
            obs = raw[0]
            frames.append(tuple(np.array(obs[k], copy=True) for k in KEYS))
            return actions

    agent = Tracked(row['candidate'])
    opponent = InProcessAgent(row['opponent'])
    side = row['candidate_side']
    try:
        pair = (agent, opponent) if side == 'left' else (opponent, agent)
        result = play_match(*pair, seed=row['seed'])
    finally:
        agent.close()
        opponent.close()
    counts = {team: {str(k): v for k, v in hist.items()} for team, hist in result.action_counts.items()}
    if (result.forfeit or result.steps != row['steps'] or counts != row['action_counts']
            or (result.goals_left, result.goals_right) != (row['goals_left'], row['goals_right'])):
        raise ValueError(f'Replay differs from validation: {record_path}')
    data = {k: np.stack(values) for k, values in zip(KEYS, zip(*frames))}
    target = OUT / record_path.parent.name / (record_path.stem + '.npz')
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **data, final_score=[row['goals_for'], row['goals_against']],
                        seed=row['seed'], side=side, record=str(record_path))
    print(f'Validated {target}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    records = []
    for step in (0, 393216):
        source = RUN / 'evaluations' / f'gs{step}'
        schedule = json.loads((source / 'schedule.json').read_text())
        for key in (schedule['candidate'], 'arena/template'):
            if fingerprint(key) != schedule['hashes'][key]:
                raise ValueError(f'Changed policy: {key}')
        index = schedule['opponents'].index('arena/template')
        for seed in schedule['seeds']:
            for side in schedule['sides']:
                records.append(source / f'match_{index}_{seed}_{side}.json')
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(replay, records))


if __name__ == '__main__':
    main()
