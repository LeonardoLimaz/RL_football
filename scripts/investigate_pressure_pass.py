"""Diagnose frozen four-player decisions and locally replay passing alternatives."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.db5_encoder import encode_raw
from core.file_io import atomic_write_json
from core.football_events_team import FootballEventTrackerTeam
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.run_opponent_study import BC, ORIGINAL, read
from scripts.collect_role_switch import BASE
from scripts.scripted_e10 import PRESSURE, OPEN, MIN_GAIN, LANE, SHOOT_X, SHORT_PASS_RANGE, direction
from scripts.study_player_count import ROOT as PREVIOUS, SEEDS

AGENT = PREVIOUS / 'players4'
OPP = 'arena/template'
ROOT = Path('runs/pressure-pass-template')
REPORT = Path('reports/passe-sob-pressao')
WINDOW = 20
VARIANTS = ('original', 'direct', 'aimed')
ANCESTORS = {'imitation':BC, 'mappo':ORIGINAL, 'before_defensive_fit':Path(BASE)}


def lane(obs):
    me = int(obs['active'])
    team = np.asarray(obs['left_team'])
    rivals = np.asarray(obs['right_team'])
    active = lambda name: np.asarray(obs.get(name + '_team_active', np.ones(5)), dtype=bool)
    defenders = rivals[active('right')]
    if not len(defenders) or np.linalg.norm(defenders-team[me], axis=1).min() >= PRESSURE:
        return False, None, False
    targets, forward = [], []
    for i in np.flatnonzero(active('left') & (np.asarray(obs['left_team_roles']) != 0)):
        delta = team[i] - team[me]
        if i == me or np.linalg.norm(defenders-team[i], axis=1).min() < OPEN:
            continue
        # Positions are in the attacking team's coordinates. Level with the ball or
        # second-last opponent is onside. This is only an instantaneous estimate.
        if len(defenders) >= 2 and team[i, 0] > max(0., obs['ball'][0], np.sort(defenders[:, 0])[-2]):
            continue
        rel = defenders - team[me]
        distance = np.linalg.norm(delta)
        if distance < 1e-6:
            continue
        along = (rel @ delta) / (delta @ delta)
        clearance = np.linalg.norm(rel - np.clip(along,0,1)[:, None]*delta, axis=1)
        if delta[0] >= MIN_GAIN and clearance.min() >= LANE:
            forward.append(int(i))
        interior = (along > 0) & (along < 1)
        if .08 <= distance <= .50 and not np.any(interior & (clearance < LANE)):
            targets.append(int(i))
    return True, max(forward or targets, key=lambda i: team[i, 0], default=None), bool(forward)


def frame(obs):
    return (int(obs['ball_owned_team']), int(obs['ball_owned_player']), int(obs['game_mode']),
            *map(int, obs['score']), float(obs['ball'][0]))


def signature(raw):
    digest = hashlib.sha256()
    for key in ('ball', 'ball_direction', 'left_team', 'right_team', 'left_team_direction',
                'right_team_direction', 'score', 'game_mode', 'ball_owned_team', 'ball_owned_player'):
        digest.update(np.asarray(raw[0][key]).tobytes())
    for obs in raw:
        digest.update(np.asarray(obs['active']).tobytes())
        digest.update(np.asarray(obs['sticky_actions']).tobytes())
    return digest.digest()


def outcome(start, frames, target):
    received = advanced = lost = False
    end = 'loose'
    for owner, player, mode, gf, ga, x in frames:
        if (gf, ga) != start[3:5] or mode != 0:
            end = 'goal_for' if gf > start[3] else 'goal_against' if ga > start[4] else 'restart'
            break
        if owner == 1:
            lost, end = True, 'loss'
            break
        if owner == 0:
            advanced |= x >= start[5] + .10
            received |= player == target
        end = 'owned' if owner == 0 else 'loose'
    return dict(loss=int(lost), retained=int(end == 'owned'), advanced=int(advanced),
                target_received=int(received), end=end)


@torch.inference_mode()
def game(task):
    seed, side = task
    path = ROOT / f'{seed}-{side}.json'
    if path.is_file():
        return
    torch.set_num_threads(1)
    actor = torch.jit.load(str(AGENT / 'policy.pt')).eval()
    ancestors = {k:torch.jit.load(str(p/'policy.pt')).eval() for k,p in ANCESTORS.items()}
    opponent = InProcessAgent(OPP)
    left = side == 'left'
    n = InProcessAgent(AGENT)
    slots = (n.controlled_players, opponent.controlled_players) if left else (opponent.controlled_players, n.controlled_players)
    original = _make_engine(*slots, seed, '5_vs_5', False, None)
    replay = None
    split = lambda raw: (raw[:slots[0]], raw[slots[0]:]) if left else (raw[slots[0]:], raw[:slots[0]])

    def decisions(raw):
        ours, theirs = split(raw)
        features = torch.from_numpy(encode_raw(ours))
        logits = actor(features)
        return ours, logits.argmax(-1).tolist(), opponent.act(theirs), logits, features

    def advance(env, a, b):
        after, _, done, _ = env.step(a+b if left else b+a)
        return after, done

    def branch(state, raw, variant, player, target, action):
        replay.set_state(state)
        trace, signatures = [], []
        tracker = FootballEventTrackerTeam()
        requested = completed = 0
        for k in range(WINDOW):
            ours, acts, others, _, features = decisions(raw)
            first = ours[0]
            if (variant != 'original' and first['ball_owned_team'] == 0 and first['ball_owned_player'] == player
                    and first['game_mode'] == 0 and k <= 1):
                slot = next((j for j,o in enumerate(ours) if o['active'] == player), None)
                if slot is not None:
                    if k == 0 and variant == 'aimed':
                        acts[slot] = direction(first['left_team'][target] - first['left_team'][player])
                    elif k == int(variant == 'aimed') and features[slot,action] > .5:
                        acts[slot] = action
                        requested = 1
            after, done = advance(replay, acts, others)
            post = split(after)[0][0]
            events = tracker.transition(first, acts[0], post, k, done, extra_requests=zip(ours[1:],acts[1:]))
            completed |= int(any(e['kind']=='pass_completed' and not e.get('ambiguous',False)
                                 and e['player']==player and e['receiver']==target for e in events))
            trace.append(frame(post))
            if variant == 'original':
                signatures.append(signature(after))
            raw = after
            if done:
                break
        return trace, signatures, requested, completed

    rows, traces, hashes, pending = [], [], [], []
    counts, actions = Counter(), Counter()
    probabilities = []
    used = False
    try:
        raw = original.reset()
        opponent.reset()  # The arena template is stateless.
        initial = frame(split(raw)[0][0])
        traces.append(initial)
        done = False
        while not done:
            step = len(hashes)
            ours, acts, others, logits, features = decisions(raw)
            first = ours[0]
            owned = int(first['ball_owned_team'])
            if owned == 1 or first['game_mode'] != 0 or (step and traces[-2][3:5] != traces[-1][3:5]):
                used = False
            slot = next((i for i,o in enumerate(ours) if owned == 0 and o['active']==o['ball_owned_player']), None)
            if slot is not None:
                counts['owned'] += 1
                counts['allowed_owned'] += int(features[slot,9:12].sum() > 0)
                counts['pass_owned'] += int(acts[slot] in (9,10,11))
            if slot is not None and first['game_mode']==0 and first['ball'][0] < SHOOT_X:
                obs = ours[slot]
                pressure, target, strict_forward = lane(obs)
                counts['open_play_before_shot_zone'] += 1
                counts['pressure'] += int(pressure)
                counts['strict_forward'] += int(strict_forward)
                if target is not None:
                    counts['lane'] += 1
                    player = int(obs['active'])
                    delta = obs['left_team'][target] - obs['left_team'][player]
                    action = 11 if np.linalg.norm(delta) <= SHORT_PASS_RANGE else 9
                    p = logits[slot].softmax(-1)
                    mass = float(p[9:12].sum())
                    rank = 1+int((logits[slot] > logits[slot,9:12].max()).sum())
                    counts['lane_allowed'] += int(features[slot,action] > .5)
                    counts['rank_top3'] += int(rank <= 3)
                    probabilities.append(mass)
                    actions[acts[slot]] += 1
                    if not used and first['steps_left'] >= WINDOW and features[slot,action] > .5:
                        used = True
                        state = original.get_state()
                        row = dict(seed=seed, side=side, step=step, player=player, target=target,
                                   x=float(first['ball'][0]), gain=float(delta[0]), original_action=acts[slot],
                                   pass_action=action, probability=mass, rank=rank, strict_forward=strict_forward)
                        for name, ancestor in ancestors.items():
                            old = ancestor(features)[slot]
                            row[f'probability_{name}'] = float(old.softmax(-1)[9:12].sum())
                            row[f'action_{name}'] = int(old.argmax())
                        pending.append((row, state, raw))
                        rows.append(row)
            raw, done = advance(original, acts, others)
            traces.append(frame(split(raw)[0][0]))
            hashes.append(signature(raw))
        replay = _make_engine(*slots, seed, '5_vs_5', False, None)
        replay.reset()
        for row, state, raw_at_step in pending:
            t = row['step']
            for variant in VARIANTS:
                trace, sig, requested, completed = branch(state,raw_at_step,variant,row['player'],row['target'],row['pass_action'])
                if variant == 'original':
                    row['reproduced'] = sig == hashes[t:t+WINDOW] and len(sig)==WINDOW
                row[variant] = dict(**outcome(traces[t],trace,row['target']),requested=requested,completed=completed)
            row['observed'] = outcome(traces[t], traces[t+1:t+1+WINDOW], row['target'])
        archived = read(PREVIOUS/'matches/players4'/f'match_1_{seed}_{side}.json')
        score = list(traces[-1][3:5])
        atomic_write_json(path, dict(seed=seed, side=side, steps=len(hashes), score=score, counts=counts,
            archived_match=(score==[archived['goals_for'],archived['goals_against']]
                            and len(hashes)==archived['steps'] and counts['owned']==archived['football_counters']['owned_steps']),
            actions=actions, probabilities=probabilities, cases=rows))
    finally:
        original.close()
        if replay is not None:
            replay.close()
        n.close()
        opponent.close()


def main():
    from importlib.metadata import version
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = read(PREVIOUS/'matches/players4/schedule.json')
    inputs = {s:fingerprint(s) for s in (AGENT.as_posix(),OPP)}
    if any(plan['hashes'][s]!=v for s,v in inputs.items()) or sha(AGENT/'db5_encoder.py')!=sha('core/db5_encoder.py'):
        raise ValueError('Frozen policy, opponent or encoder mismatch')
    from gfootball.env import football_action_set
    passes = [str(a) for a in football_action_set.action_set_dict['default'][9:12]]
    if passes != ['long_pass','high_pass','short_pass']:
        raise ValueError(passes)
    protocol = dict(seeds=SEEDS, sides=plan['sides'], inputs=inputs, version=version('gfootball'),
                    sha256=sha(__file__), window=WINDOW, passes=passes,
                    ancestors={str(p):sha(p/'policy.pt') for p in ANCESTORS.values()})
    marker = ROOT/'protocol.json'
    if marker.exists() and read(marker)!=protocol:
        raise ValueError('Diagnostic inputs changed since the cached matches')
    atomic_write_json(marker, protocol)
    tasks = [(s,side) for s in SEEDS for side in plan['sides']]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(game, tasks))
    from scripts.summarize_pressure_pass import summarize
    summarize(ROOT, REPORT, tasks)


if __name__ == '__main__':
    main()
