"""Training-only movement labels for the first defensive possession after a turnover."""
import numpy as np
from scripts.scripted_e10 import direction


class AfterLoss:
    def __init__(self):
        self.last_owner = -1
        self.defending = False

    def targets(self, raw):
        obs = raw[0]
        team = int(obs['ball_owned_team'])
        labels = [-1] * len(raw)
        if obs['game_mode'] != 0:
            self.last_owner = -1
            self.defending = False
            return labels
        if team == 0:
            self.defending = False
        elif team == 1 and self.last_owner == 0:
            self.defending = True
        if team != -1:
            self.last_owner = team
        if team != 1 or not self.defending:
            return labels

        active = np.array([int(o['active']) for o in raw])
        positions = np.asarray(obs['left_team'])[active]
        field = [i for i, p in enumerate(active) if obs['left_team_roles'][p] != 0]
        if len(field) < 2:
            return labels
        ball = np.asarray(obs['ball'][:2])
        press = min(field, key=lambda i: (np.linalg.norm(positions[i]-ball), active[i]))
        # Put the cover player on the line to our goal, at most 0.25 behind the carrier.
        toward_goal = np.array([-0.98, 0.0]) - ball
        anchor = ball + toward_goal * min(.65, .25 / max(1e-6, np.linalg.norm(toward_goal)))
        cover = min((i for i in field if i != press),
                    key=lambda i: (np.linalg.norm(positions[i]-anchor), active[i]))
        if np.linalg.norm(ball - positions[press]) > .015:
            labels[press] = direction(ball - positions[press])
        if np.linalg.norm(anchor - positions[cover]) > .035:
            labels[cover] = direction(anchor - positions[cover])
        else:
            labels[cover] = 14 if any(raw[cover]['sticky_actions'][:8]) else 0
        return labels
