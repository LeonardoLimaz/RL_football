from types import SimpleNamespace
import gymnasium as gym
import numpy as np
import pytest
import torch

from core.football_features import available_actions
from networks.discrete_actor_critic import DiscreteActorCritic
from scripts.export_submission import _GreedyPolicy
from tests.test_football_features import raw


def observation(**updates):
    obs = raw()
    obs.update(game_mode=0)
    obs.update(updates)
    return obs


def test_mask_preserves_first_touch_and_set_piece_ball_actions():
    for owner in (-1, 1):
        obs = observation(ball_owned_team=owner, ball_owned_player=-1)
        assert available_actions(obs)[9:13].all()
        obs['ball'] = [-.8, -.3, 0.]
        assert not available_actions(obs)[9:13].any()
        for mode in range(1, 7):
            obs['game_mode'] = mode
            assert available_actions(obs)[9:13].all()
    # Never ban a possession action merely because animation separates the ball.
    assert available_actions(observation(ball=[.8, .3, 0.]))[9:13].all()


def test_release_masks_follow_sticky_state_and_tackle_follows_ownership():
    mask = available_actions(observation())
    assert mask[0] == 1 and mask[1:9].all()
    assert not mask[[14, 15, 16, 18]].any()
    obs = observation(sticky_actions=[1]*10, ball_owned_team=1)
    assert available_actions(obs)[[14, 15, 16, 18]].all()
    with pytest.raises(ValueError):
        available_actions(obs, 'unknown')


def network(masked):
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (158 if masked else 139,)),
                             single_action_space=gym.spaces.Discrete(19))
    torch.manual_seed(1)
    return DiscreteActorCritic(spaces, hidden_layers_size=16, action_mask=masked)


def test_mask_preserves_initial_weights_and_critic_and_ppo_log_probs():
    plain, masked = network(False), network(True)
    for name, value in plain.state_dict().items():
        torch.testing.assert_close(value, masked.state_dict()[name], rtol=0, atol=0)
    features = torch.randn(1000, 139)
    mask = torch.ones(1000, 19)
    mask[:500, 9:13] = 0
    mask[500:] = 0
    mask[500:, 12] = 1  # single allowed action, zero entropy
    x = torch.cat([features, mask], -1)
    actions, old_logp, entropy, values = masked.get_action_and_value(x)
    assert mask.gather(1, actions[:, None]).all()
    torch.testing.assert_close(values, plain.get_value(features), rtol=0, atol=0)
    torch.testing.assert_close(old_logp, masked.get_action_and_value(x, actions)[1], rtol=0, atol=0)
    assert torch.isfinite(entropy).all() and (entropy[500:] == 0).all()
    # Exercise the PPO update path with an observation-specific mask.
    optimizer = torch.optim.Adam(masked.parameters(), lr=.001)
    optimizer.zero_grad()
    loss = -old_logp.mean() - .01*entropy.mean() + values.square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in masked.parameters())
    optimizer.step()
    assert torch.isfinite(masked.get_action_and_value(x, actions)[1]).all()
    traced = torch.jit.trace(_GreedyPolicy(masked), x[:1])
    # Trace must use each new observation's mask, not freeze the example mask.
    assert torch.equal(traced(x), masked.act(x, deterministic=True))
    assert (traced(x)[500:] == 12).all()


def test_mask_config_rejects_wrong_shape():
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-1, 1, (139,)),
                             single_action_space=gym.spaces.Discrete(19))
    with pytest.raises(ValueError):
        DiscreteActorCritic(spaces, action_mask=True)
