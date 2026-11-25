"""Describe turnovers and defensive cover in the verified template replays."""
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np

from scripts.scripted_e10 import _distance_to_segment, OPEN, LANE, MIN_GAIN, PRESSURE


OUT = Path('runs/opponent-study/seed167/template-diagnosis')


def turnover(d, t):
    owner = int(d['ball_owned_player'][t])
    team = d['left_team'][t]
    rivals = d['right_team'][t]
    me = team[owner]
    outlets = []
    for i, mate in enumerate(team):
        if i == owner or d['left_team_roles'][t, i] == 0:
            continue
        if np.linalg.norm(rivals - mate, axis=1).min() < OPEN:
            continue
        if min(_distance_to_segment(r, me, mate) for r in rivals) >= LANE:
            outlets.append(float(mate[0] - me[0]))
    return dict(last_own_frame=t, loss_x=float(d['ball'][t, 0]),
                pressured=bool(np.linalg.norm(rivals - me, axis=1).min() < PRESSURE),
                open_outlet=bool(outlets), open_forward=any(dx >= MIN_GAIN for dx in outlets))


def coverage(d, t):
    ball = d['ball'][t, :2]
    field = d['left_team_roles'][t] != 0
    defenders = d['left_team'][t, field]
    velocity = d['left_team_direction'][t, field]
    delta = ball - defenders
    distance = np.linalg.norm(delta, axis=1)
    scale = distance * np.linalg.norm(velocity, axis=1)
    cosine = (velocity * delta).sum(axis=1) / np.maximum(scale, 1e-10)
    threats = [r for i, r in enumerate(d['right_team'][t])
               if d['right_team_roles'][t, i] != 0 and i != d['ball_owned_player'][t]
               and r[0] <= ball[0] and np.linalg.norm(defenders-r, axis=1).min() >= OPEN]
    return dict(entry_frame=t, defenders=int((defenders[:, 0] <= ball[0]).sum()),
                converging=int(((distance <= .30) & (cosine >= .65)).sum()), free_runner=bool(threats))


def analyze(path):
    with np.load(path) as source:
        d = {k: source[k] for k in source.files}
    return analyze_trace(d, path.parent.name)


def analyze_trace(d, model):
    scores = np.vstack((d['score'], d['final_score']))
    deltas = np.diff(scores, axis=0)
    if np.any(deltas < 0) or not np.array_equal(deltas.sum(axis=0), d['final_score']):
        raise ValueError(f'Score orientation differs: {model}')
    base = dict(model=model, seed=int(d['seed']), side=str(d['side']))
    goals, attacks = [], []
    attack = None
    last_own = None
    for t, team in enumerate(d['ball_owned_team']):
        if t and d['game_mode'][t] != 0 and d['game_mode'][t] != d['game_mode'][t-1]:
            attack = last_own = None
        if team == 0:
            last_own = t
            attack = None
        elif team == 1:
            if attack is None:
                attack = dict(**base, regain=t, regain_x=float(d['ball'][t, 0]), conceded=False)
                if last_own is not None:
                    attack.update(turnover(d, last_own))
                attacks.append(attack)
                last_own = None
            if 'entry_frame' not in attack and d['ball'][t, 0] <= -.50:
                attack.update(coverage(d, t))
        if deltas[t, 1]:
            if attack is not None:
                attack['conceded'] = True
            row = dict(attack or base, goal_frame=t+1)
            if attack is not None:
                row['steps_since_regain'] = t+1-attack['regain']
            goals.append(row)
        if deltas[t].any():
            attack = last_own = None
    assert len(goals) == d['final_score'][1]
    return goals, attacks


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def describe(goals, attacks):
    fast = [r for r in goals if 'loss_x' in r and r['loss_x'] < 0 and r['regain_x'] < 0
            and r['steps_since_regain'] <= 50]
    covered = [r for r in goals if 'entry_frame' in r]
    entries = [r for r in attacks if 'entry_frame' in r]
    few = [r for r in entries if r['defenders'] <= 1]
    many = [r for r in entries if r['defenders'] >= 2]
    return dict(goals=len(goals), own_half_turnover_goal_50=len(fast),
                pressured_open=sum(r['pressured'] and r['open_outlet'] for r in fast),
                open_outlet=sum(r['open_outlet'] for r in fast), open_forward=sum(r['open_forward'] for r in fast),
                goals_with_entry=len(covered), defenders_on_goals=dict(Counter(r['defenders'] for r in covered)),
                multiple_converging=sum(r['converging'] >= 2 for r in covered),
                converging_and_free=sum(r['converging']>=2 and r['free_runner'] for r in covered),
                entries_with_few=len(few), goals_with_few=sum(r['conceded'] for r in few),
                entries_with_many=len(many), goals_with_many=sum(r['conceded'] for r in many))


if __name__ == '__main__':
    summaries = {}
    all_goals, all_attacks = [], []
    for label in ('gs0', 'gs393216'):
        paths = sorted((OUT / label).glob('*.npz'))
        if len(paths) != 8:
            raise ValueError(f'Expected eight replay files for {label}')
        goals, attacks = [], []
        for path in paths:
            g, a = analyze(path)
            goals.extend(g)
            attacks.extend(a)
        all_goals.extend(goals)
        all_attacks.extend(attacks)
        summaries[label] = describe(goals, attacks)
    save_csv(OUT/'goals.csv', all_goals)
    save_csv(OUT/'attacks.csv', all_attacks)
    output = json.dumps(summaries, indent=2)
    (OUT/'summary.json').write_text(output+'\n', encoding='utf-8')
    print(output)
