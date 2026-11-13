"""Frente B: MAPPO = E8 shared actor + centralized PopArt critic (CTDE).

Only the critic changes. The actor, basic_5 encoder, masks and arena export are
the E8 ones; the centralized critic exists only during training and is never
exported. Reference: Yu et al., arXiv:2103.01955.

Axis convention (the main source of bugs): worker features are
``[..., rows, 133]`` with rows 0..3 the controlled outfield players (actor
inputs) and, optionally, row 4 the AI goalkeeper (critic context only).
The global state is the raw player-major concatenation of the 114 physical
features of every row at the same instant t: ``[row0 | row1 | ... ]``.
The single V(s) is replicated on the player axis, so GAE, PPO minibatching
and the PopArt per-transition decay are exactly those of the E8 trainer.
"""
import copy
import torch
from torch import nn
from networks.db5_ippo import DB5Policy, masked_logits

PLAYERS = 4
FEATURES = 114


def global_state(features):
    """[..., rows, 133] -> [..., rows * 114]; masks (first 19) are excluded."""
    return features[..., 19:].reshape(*features.shape[:-2], features.shape[-2] * FEATURES)


class DB5Actor(nn.Module):
    """Actor-only module exported to the arena (same forward as DB5Policy)."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observations):
        return masked_logits(self.actor, observations)


class DB5MAPPOPolicy(DB5Policy):
    """Single centralized V shared by the 4 players; single PopArt statistic."""

    def __init__(self, goalkeeper=True):
        self.rows = PLAYERS + int(goalkeeper)
        super().__init__(critic_inputs=self.rows * FEATURES)

    def critic_input(self, features):
        if features.shape[-2] != self.rows:
            raise ValueError(f'MAPPO critic expects {self.rows} rows, got {features.shape[-2]}')
        state = global_state(features)
        # Same V(s_t) for every player: [..., S] -> [..., 4, S] (a view, no copy).
        return state.unsqueeze(-2).expand(*state.shape[:-1], PLAYERS, state.shape[-1])

    def normalized_value(self, state):
        return self.critic(state).squeeze(-1)

    def export_module(self):
        """Decentralized execution: the arena checkpoint carries only the actor."""
        return DB5Actor(copy.deepcopy(self.actor))
