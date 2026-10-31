"""Read-only decomposition of football rewards; never changes learner rewards."""
from collections import deque
import numpy as np


class FootballRewardMetrics:
    def __init__(self, num_envs):
        self.score = np.zeros(num_envs)
        self.bonus = np.zeros(num_envs)
        self.recent_score = deque(maxlen=100)
        self.recent_bonus = deque(maxlen=100)
        self.score_total = 0.0
        self.bonus_total = 0.0
        self.steps = 0

    def update(self, rewards, infos, done):
        if 'score_reward' not in infos:
            return
        scoring = np.asarray(infos['score_reward'], dtype=float)
        valid = np.asarray(infos.get('_score_reward', np.ones(len(self.score))), dtype=bool)
        bonus = np.asarray(rewards, dtype=float) - scoring
        self.score[valid] += scoring[valid]
        self.bonus[valid] += bonus[valid]
        self.score_total += float(scoring[valid].sum())
        self.bonus_total += float(bonus[valid].sum())
        self.steps += int(valid.sum())
        for i in np.flatnonzero(np.asarray(done) & valid):
            self.recent_score.append(float(self.score[i]))
            self.recent_bonus.append(float(self.bonus[i]))
            self.score[i] = self.bonus[i] = 0

    def metrics(self):
        if not self.steps:
            return {}
        result = {'football/scoring_total': self.score_total,
                  'football/bonus_total': self.bonus_total,
                  'football/measured_steps': self.steps}
        if self.recent_score:
            result.update({'football/scoring_mean_last100': float(np.mean(self.recent_score)),
                           'football/bonus_mean_last100': float(np.mean(self.recent_bonus))})
        return result

    def state_dict(self):
        # Episodes restart on resume, so do not restore partially played games.
        return dict(score_total=self.score_total, bonus_total=self.bonus_total, steps=self.steps,
                    recent_score=list(self.recent_score), recent_bonus=list(self.recent_bonus))

    def load_state_dict(self, state):
        self.score_total = float(state.get('score_total', 0))
        self.bonus_total = float(state.get('bonus_total', 0))
        self.steps = int(state.get('steps', 0))
        self.recent_score = deque(state.get('recent_score', []), maxlen=100)
        self.recent_bonus = deque(state.get('recent_bonus', []), maxlen=100)
        self.score.fill(0)
        self.bonus.fill(0)
