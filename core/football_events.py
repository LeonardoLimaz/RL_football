"""Conservative raw-observation event hypotheses, independent of rewards.

The engine exposes ownership and ball motion, not an official kick/contact log.
These events are diagnostic candidates. No reward is paid by this module.
Player IDs are retained across changes of the currently controlled player.
All coordinates must be in the observing team's frame (GRF already mirrors).
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class EventConfig:
    request_window: int = 12
    contact_distance: float = .05
    min_speed_xy: float = .012
    min_delta_velocity_xy: float = .008
    max_flight_steps: int = 60
    min_pass_travel: float = .03
    assist_window: int = 150
    first_touch_margin: float = .005


def owner(raw):
    return int(raw['ball_owned_team']), int(raw['ball_owned_player'])


class FootballEventTracker:
    def __init__(self, config=None):
        self.config = config or EventConfig()
        self.reset()

    def reset(self):
        self.pending = {}
        self.flight = None
        self.last_pass = None
        self.event_index = 0

    def _register_request(self, before, action, step):
        """Remember a pass/shot command given by the player ``before['active']`` while near the ball."""
        cfg = self.config
        player = int(before['active'])
        ball = np.asarray(before['ball'][:2], dtype=float)
        pos = np.asarray(before['left_team'][player], dtype=float)
        near = float(np.linalg.norm(ball-pos)) <= cfg.contact_distance
        if int(action) in (9, 10, 11, 12) and near:
            kind = 'shot' if int(action) == 12 else 'pass'
            old = self.pending.get(player)
            if old:
                old['ambiguous'] |= old['kind'] != kind or old['action'] != int(action)
                old['request_steps'].append(int(step))
            else:
                self.pending[player] = dict(player=player, kind=kind, action=int(action),
                                            request_steps=[int(step)], ambiguous=False)

    def transition(self, before, action, after, step, done=False, extra_requests=()):
        """``extra_requests``: (before_i, action_i) of the OTHER controlled players this step.

        The tracker was validated with one controlled player; with several, every controlled
        player's command is registered here and the contact logic (shared ball) is unchanged.
        """
        cfg = self.config
        events = []

        def emit(kind, **fields):
            row = dict(id=self.event_index, kind=kind, step=int(step), **fields)
            self.event_index += 1
            events.append(row)
            return row

        score_change = np.asarray(after['score'])-np.asarray(before['score'])
        if score_change.any():
            goal = emit('goal', score=list(map(int, after['score'])), delta=list(map(int, score_change)))
            flight = self.flight
            if score_change[0] > 0 and flight and flight['kind'] == 'shot' and not flight['ambiguous'] and step-flight['kick_step'] <= cfg.max_flight_steps:
                emit('goal_credit_candidate', goal_event=goal['id'], player=flight['player'],
                     request_steps=flight['request_steps'], kick_step=flight['kick_step'])
                passed = self.last_pass
                if passed and passed['receiver'] == flight['player'] and step-passed['step'] <= cfg.assist_window:
                    emit('assist_credit_candidate', goal_event=goal['id'], player=passed['player'],
                         receiver=passed['receiver'], request_steps=passed['request_steps'],
                         kick_step=passed['kick_step'])
            else:
                emit('goal_unattributed', goal_event=goal['id'], reason='No unambiguous tracked shot by controlled player')
            self.pending.clear(); self.flight = None; self.last_pass = None
            return events

        # Dead-ball boundaries can teleport the ball. Never interpret that as a kick.
        if before['game_mode'] != after['game_mode']:
            if self.flight:
                emit('flight_unresolved', reason='game_mode_changed', **{k:v for k,v in self.flight.items() if k != 'kind'}, kick_kind=self.flight['kind'])
            self.pending.clear(); self.flight = None; self.last_pass = None
            return events

        post_owner = owner(after)
        if self.last_pass:
            if step-self.last_pass['step'] > cfg.assist_window or post_owner[0] == 1 or (
                    post_owner[0] == 0 and post_owner[1] != self.last_pass['receiver']):
                self.last_pass = None

        # Finish an existing flight before considering a new request/contact.
        if self.flight:
            f = self.flight
            if post_owner[0] != -1:
                travel = float(np.linalg.norm(np.asarray(after['ball'][:2])-np.asarray(f['origin'])))
                if f['kind'] == 'pass' and post_owner[0] == 0 and post_owner[1] != f['player'] and travel >= cfg.min_pass_travel:
                    event = emit('pass_completed', **{k:v for k,v in f.items() if k != 'kind'}, receiver=post_owner[1], travel=travel)
                    if not f['ambiguous']:
                        self.last_pass = event
                else:
                    emit('flight_recovered', **{k:v for k,v in f.items() if k != 'kind'}, kick_kind=f['kind'],
                         recovering_team=post_owner[0], recovering_player=post_owner[1], travel=travel)
                self.flight = None
            elif step-f['kick_step'] > cfg.max_flight_steps:
                emit('flight_unresolved', reason='timeout', **{k:v for k,v in f.items() if k != 'kind'}, kick_kind=f['kind'])
                self.flight = None

        ball = np.asarray(before['ball'][:2], dtype=float)
        pre_owner = owner(before)
        # Prune even when control has switched; never move a request to the new player.
        self.pending = {p:r for p,r in self.pending.items() if step-r['request_steps'][0] <= cfg.request_window}
        self._register_request(before, action, step)
        for other_before, other_action in extra_requests:
            self._register_request(other_before, other_action, step)

        velocity = np.asarray(before['ball_direction'][:2])
        next_velocity = np.asarray(after['ball_direction'][:2])
        speed = float(np.linalg.norm(next_velocity))
        impulse = float(np.linalg.norm(next_velocity-velocity))
        if not self.flight and post_owner == (-1, -1) and speed >= cfg.min_speed_xy and impulse >= cfg.min_delta_velocity_xy:
            possibilities = []
            for p, request in self.pending.items():
                distance = float(np.linalg.norm(ball-np.asarray(before['left_team'][p])))
                if distance > cfg.contact_distance or pre_owner not in ((0, p), (-1, -1)):
                    continue
                # Free-ball contact is ambiguous if another player is as close.
                other = [np.linalg.norm(ball-np.asarray(x)) for i,x in enumerate(before['left_team']) if i != p]
                other.extend(np.linalg.norm(ball-np.asarray(x)) for x in before['right_team'])
                contested = pre_owner[0] == -1 and other and min(other) < distance+cfg.first_touch_margin
                possibilities.append(dict(request, request_steps=list(request['request_steps']),
                    ambiguous=bool(request['ambiguous'] or contested), distance=distance,
                    kick_step=int(step), origin=ball.tolist(), speed_xy=speed, delta_velocity_xy=impulse,
                    first_touch=pre_owner[0] == -1))
            if len(possibilities) == 1:
                self.flight = possibilities[0]
                f = self.flight
                emit('kick_candidate', **{k:v for k,v in f.items() if k != 'kind'}, kick_kind=f['kind'])
                self.pending.clear()
            elif len(possibilities) > 1:
                emit('contact_ambiguous', players=[p['player'] for p in possibilities])
                self.pending.clear()

        if done:
            if self.flight:
                emit('flight_unresolved', reason='episode_end', **{k:v for k,v in self.flight.items() if k != 'kind'},
                     kick_kind=self.flight['kind'])
            self.pending.clear(); self.flight = None; self.last_pass = None
        return events


def analyze(rows, config=None):
    tracker = FootballEventTracker(config)
    events = []
    for row in rows:
        events.extend(tracker.transition(row['before'], row['action'], row['after'], row['step'], row.get('done', False)))
    return events
