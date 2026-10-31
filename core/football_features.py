"""Stateless enhanced139 encoder shared verbatim by training and submission.

Coordinates must already be in the observing team's frame (as GRF supplies).
No statistics learned from evaluation, hidden simulator state or previous action.
"""
import numpy as np

FEATURE_DIM = 139
STICKY_START = 115
ACTION_MASK_DIM = 19


def available_actions(raw, mode='conservative_v1'):
    """Heuristic availability, not an engine legality oracle.

    Keep first-touch passes/shots near free or opponent-owned balls and all
    set-piece ball actions. No shooting-zone restriction in this ablation.
    Coordinates are already in the observing team's frame, including right.
    """
    if mode != 'conservative_v1':
        raise ValueError(f'Unsupported action mask: {mode}')
    mask = np.ones(ACTION_MASK_DIM, dtype=np.float32)
    sticky = np.asarray(raw['sticky_actions'], dtype=bool)
    if not sticky[:8].any():
        mask[14] = 0  # release direction
    if not sticky[8]:
        mask[15] = 0  # release sprint
    if not sticky[9]:
        mask[18] = 0  # release dribble
    active = int(raw['active'])
    owns = raw['ball_owned_team'] == 0 and raw['ball_owned_player'] == active
    distance = np.linalg.norm(np.asarray(raw['left_team'][active])-np.asarray(raw['ball'][:2]))
    if int(raw['game_mode']) == 0 and distance > .05 and not owns:
        mask[[9, 10, 11, 12, 17]] = 0
    if owns:
        mask[16] = 0  # slide tackle while controlling the ball
    # Idle and movement are always available, even for terminal observations.
    return mask


def additional_features(raw):
    active = int(raw['active'])
    player = np.asarray(raw['left_team'][active], dtype=np.float32)
    ball = np.asarray(raw['ball'][:2], dtype=np.float32)
    goal_delta = np.array([1., 0.], dtype=np.float32) - player
    opponents = np.asarray(raw['right_team'], dtype=np.float32)
    opponent_active = np.asarray(raw.get('right_team_active', np.ones(len(opponents))), dtype=bool)
    opponents = opponents[opponent_active]
    if len(opponents):
        deltas = opponents-player
        distances = np.linalg.norm(deltas,axis=1)
        nearest = int(distances.argmin())
        opponent_delta, opponent_distance = deltas[nearest], distances[nearest]
    else:
        opponent_delta, opponent_distance = np.zeros(2,dtype=np.float32), 2.
    teammates = np.asarray(raw['left_team'],dtype=np.float32)
    teammate_active = np.asarray(raw.get('left_team_active',np.ones(len(teammates))),dtype=bool).copy()
    teammate_active[active] = False
    teammates = teammates[teammate_active]
    teammate_distance = np.linalg.norm(teammates-player,axis=1).min() if len(teammates) else 2.
    has_ball = raw['ball_owned_team'] == 0 and raw['ball_owned_player'] == active
    extra = np.concatenate([
        np.asarray(raw['sticky_actions'],dtype=np.float32),
        [float(has_ball),float(raw['ball_owned_team'] == -1)],
        [np.clip(raw['steps_left']/3000.,0.,1.),np.clip((raw['score'][0]-raw['score'][1])/5.,-1.,1.)],
        [raw['left_team_tired_factor'][active]], (ball-player)/2., goal_delta/2.,
        [np.linalg.norm(goal_delta)/2.], opponent_delta/2., [opponent_distance/2.,teammate_distance/2.],
    ]).astype(np.float32)
    assert extra.shape == (24,)
    return extra


def encode_observations(observations, action_mask=None):
    from gfootball.env.wrappers import Simple115StateWrapper
    base = Simple115StateWrapper.convert_observation(observations, True)
    extra = np.stack([additional_features(raw) for raw in observations])
    result = np.concatenate([base,extra],axis=-1).astype(np.float32)
    if result.shape[-1] != FEATURE_DIM or not np.isfinite(result).all():
        raise ValueError('Invalid enhanced139 observation')
    if action_mask is not None:
        masks = np.stack([available_actions(raw, action_mask) for raw in observations])
        result = np.concatenate([result, masks], axis=-1)
    return result
