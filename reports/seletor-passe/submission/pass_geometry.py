import numpy as np

PRESSURE=0.1
OPEN=0.1
MIN_GAIN=0.05
LANE=0.05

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
