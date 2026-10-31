"""E9 bounded potential shaping; no rewards for requested actions or event guesses."""
import numpy as np


def attack_potential(raw):
    if int(raw['ball_owned_team']) != 0 or int(raw['game_mode']) != 0:
        return 0.0
    x, y = np.asarray(raw['ball'][:2], dtype=float)
    progression = float(np.clip((x + 1) / 2, 0, 1))
    centrality = float(np.clip(1 - abs(y) / .42, 0, 1))
    return (0.25 + 0.75 * progression) * (0.8 + 0.2 * centrality)


def shaping_reward(before, after, done, gamma=0.9995, scale=2.0):
    # Zero potential at the finite-horizon terminal is essential: no leftover
    # reward for merely holding the ball when the match ends.
    next_potential = 0.0 if done else attack_potential(after)
    return float(scale * (gamma * next_potential - attack_potential(before)))


def entropy_coefficient(step, budget, arm):
    if arm == 'control':
        return 0.01
    fraction = min(1.0, max(0.0, step / max(1, budget / 2)))
    return 0.01 + fraction * (0.001 - 0.01)
