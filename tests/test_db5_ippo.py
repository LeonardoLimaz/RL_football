from pathlib import Path
import numpy as np
import torch
from core.db5_encoder import encode_raw
from networks.db5_ippo import DB5Policy, gae


def raw(active=1, x=0.0):
    team = np.array([[-0.95, 0], [x, 0], [0.2, 0.2], [-0.4, 0.1], [0.4, -0.1]])
    return dict(active=active, left_team=team, left_team_direction=np.zeros((5, 2)),
        left_team_roles=np.array([0, 2, 3, 4, 9]), left_team_tired_factor=np.zeros(5),
        right_team=team * -1, right_team_direction=np.zeros((5, 2)),
        right_team_tired_factor=np.zeros(5), sticky_actions=np.zeros(10),
        ball=np.array([x, 0, 0]), ball_direction=np.zeros(3), ball_owned_team=0,
        ball_owned_player=1, game_mode=0)


def test_basic5_dimensions_and_tactical_mask():
    rows = encode_raw([raw(i, 0.75) for i in range(1, 5)])
    assert rows.shape == (4, 133)
    assert rows[0, 12] == 1 and rows[0, 9] == rows[0, 10] == 0
    assert rows[1:, 12].sum() == 0
    back = encode_raw([raw(1, -0.5)])[0]
    assert back[12] == 0 and back[11] == 1 and back[1] == 1
    o = raw(1, -0.9); o['game_mode'] = 2
    assert np.flatnonzero(encode_raw([o])[0, :19]).tolist() == [0, 9, 10, 11]


def test_popart_preserves_physical_values_and_optimizer_state():
    torch.set_num_threads(1); torch.manual_seed(1)
    model = DB5Policy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.randn(32, 133); x[:, :19] = 1
    model.value(x).square().mean().backward(); optimizer.step()
    before = model.value(x).detach().clone()
    logits = model(x).detach().clone()
    model.update_popart(torch.linspace(-200, 300, 4096), optimizer)
    torch.testing.assert_close(model.value(x), before, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(model(x), logits)
    assert model.value_std > 1
    assert all(torch.isfinite(v).all() for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v))


def test_gae_does_not_cross_episodes_or_players():
    rewards = torch.tensor([[1., 2.], [100., 200.]])
    values = torch.zeros(2, 2, 4)
    values[0, 0] = torch.arange(4.)
    dones = torch.tensor([[1., 0.], [1., 1.]])
    advantages, returns = gae(rewards, values, torch.ones(2, 4) * 9999, dones, 1., 1.)
    torch.testing.assert_close(returns[0, 0], torch.ones(4))
    torch.testing.assert_close(advantages[0, 0], 1 - torch.arange(4.))
    torch.testing.assert_close(returns[0, 1], torch.ones(4) * 202)


def test_export_matches_actor_and_never_picks_masked_action(tmp_path):
    from scripts.db5_runtime import export_policy
    torch.set_num_threads(1)
    model = DB5Policy().eval()
    obs = [raw(i, 0.75) for i in range(1, 5)]
    x = torch.from_numpy(encode_raw(obs))
    with torch.no_grad():
        expected = model(x).argmax(-1)
        assert x[torch.arange(4), expected].min() == 1
    path = Path(export_policy(model, tmp_path / 'submission'))
    jit = torch.jit.load(str(path / 'policy.pt'))
    torch.testing.assert_close(jit(x), model(x))
    torch.testing.assert_close(jit(x[:1]), model(x[:1]))


def test_ppo_update_changes_parameters_and_is_finite():
    from scripts.train_db5 import update
    torch.set_num_threads(1); torch.manual_seed(7)
    model = DB5Policy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    obs = torch.randn(8, 2, 4, 133); obs[..., :19] = 1; obs[..., 12] = 0
    with torch.no_grad():
        dist = torch.distributions.Categorical(logits=model(obs))
        actions = dist.sample(); logp = dist.log_prob(actions)
    before = model.actor[-1].weight.detach().clone()
    cfg = dict(epochs=2, minibatch=32, clip=.2, value_coef=1, entropy_coef=.01, max_grad_norm=.5, target_kl=.03)
    metrics = update(model, optimizer, obs, actions, logp, torch.randn(8, 2, 4), torch.randn(8, 2, 4), cfg)
    assert np.isfinite(list(metrics.values())).all()
    assert not torch.equal(before, model.actor[-1].weight)


def test_checkpoint_restores_optimizer_popart_and_next_random_draw(tmp_path):
    from core.checkpoint import save_checkpoint, load_checkpoint, apply_rng_state
    torch.set_num_threads(1); torch.manual_seed(19)
    model = DB5Policy()
    optimizer = torch.optim.Adam(model.parameters())
    x = torch.randn(4, 133); x[:, :19] = 1
    model.value(x).square().mean().backward(); optimizer.step()
    model.update_popart(torch.arange(16.), optimizer)
    expected_value = model.value(x).detach().clone()
    path = save_checkpoint(tmp_path, 1024, dict(model=model.state_dict(), optimizer=optimizer.state_dict()))
    expected_random = torch.rand(12)
    bundle = load_checkpoint(path)
    restored = DB5Policy(); restored.load_state_dict(bundle['algorithm']['model'])
    restored_optimizer = torch.optim.Adam(restored.parameters())
    restored_optimizer.load_state_dict(bundle['algorithm']['optimizer'])
    apply_rng_state(bundle['rng'], cuda=False)
    torch.testing.assert_close(torch.rand(12), expected_random, atol=0, rtol=0)
    torch.testing.assert_close(restored.value(x), expected_value, atol=0, rtol=0)
    for left, right in zip(optimizer.state.values(), restored_optimizer.state.values()):
        for key in left:
            torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
