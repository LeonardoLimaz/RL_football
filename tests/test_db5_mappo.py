"""Frente B: MAPPO centralized critic on top of the unchanged E8 actor/export."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from core.db5_encoder import encode_raw
from networks.db5_ippo import DB5Policy, gae
from networks.db5_mappo import DB5MAPPOPolicy, global_state
from scripts.db5_runtime import encode_team
from tests.test_db5_ippo import raw

CFG = dict(epochs=2, minibatch=32, clip=.2, value_coef=1, entropy_coef=.01, max_grad_norm=.5, target_kl=.03)


def features(*shape, rows=5):
    x = torch.randn(*shape, rows, 133)
    x[..., :19] = 1
    return x


def test_global_state_is_player_major_concat_without_masks():
    x = features(3, 2, rows=5)
    for row in range(5):
        x[..., row, 19:] = 100 * row + torch.arange(114.)
    x[..., 19] = torch.arange(6.).reshape(3, 2, 1)  # tag each (time, env) cell
    state = global_state(x)
    assert state.shape == (3, 2, 570)
    for row in range(5):
        torch.testing.assert_close(state[..., row * 114:(row + 1) * 114], x[..., row, 19:])
    model = DB5MAPPOPolicy(goalkeeper=True)
    critic = model.critic_input(x)
    assert critic.shape == (3, 2, 4, 570)
    # Same global state for every player; time/env axes not mixed.
    for player in range(4):
        torch.testing.assert_close(critic[:, :, player], state)
    assert not torch.equal(critic[0, 0, 0], critic[0, 1, 0])
    assert not torch.equal(critic[0, 0, 0], critic[1, 0, 0])


def test_critic_rows_must_match_goalkeeper_flag():
    with pytest.raises(ValueError):
        DB5MAPPOPolicy(goalkeeper=True).critic_input(features(2, rows=4))
    assert DB5MAPPOPolicy(goalkeeper=False).critic_input(features(2, rows=4)).shape == (2, 4, 456)


def test_actor_sees_only_own_observation_and_ignores_keeper_row():
    torch.manual_seed(3)
    model = DB5MAPPOPolicy()
    x = features(6, rows=5)
    logits = model(x[:, :4])
    y = x.clone(); y[:, 4] = torch.randn(6, 133); y[:, 1, 19:] += torch.randn(6, 114)  # keeper and player 1
    changed = model(y[:, :4])
    torch.testing.assert_close(changed[:, [0, 2, 3]], logits[:, [0, 2, 3]])
    assert not torch.allclose(changed[:, 1], logits[:, 1])


def test_centralized_value_is_shared_by_the_four_players():
    torch.manual_seed(4)
    model = DB5MAPPOPolicy()
    x = features(5, 3)
    value = model.value(model.critic_input(x))
    assert value.shape == (5, 3, 4)
    torch.testing.assert_close(value, value[..., :1].expand_as(value))
    # Any player's (or the keeper's) features move the shared value.
    y = x.clone(); y[:, :, 4, 19:] += torch.randn(5, 3, 114)
    assert not torch.allclose(model.value(model.critic_input(y)), value)


def test_gae_with_global_value_respects_terminals_and_player_axis():
    torch.manual_seed(5)
    model = DB5MAPPOPolicy()
    obs = features(4, 2)
    with torch.no_grad():
        values = model.value(model.critic_input(obs))
        next_value = model.value(model.critic_input(features(2))) + 1e6
    rewards = torch.tensor([[0., 1.], [5., 0.], [0., -5.], [0., 0.]])
    dones = torch.tensor([[0., 0.], [1., 0.], [0., 0.], [0., 1.]])
    advantages, returns = gae(rewards, values, next_value, dones, .99, .95)
    assert advantages.shape == (4, 2, 4)
    torch.testing.assert_close(advantages, advantages[..., :1].expand_as(advantages))
    # Terminal at t=1 (env 0) and t=3 (env 1): the huge bootstrap never leaks back.
    torch.testing.assert_close(returns[1, 0], torch.full((4,), 5.))
    torch.testing.assert_close(returns[3, 1], torch.zeros(4))
    assert returns[3, 0, 0] > 1e5  # unterminated env bootstraps normally
    assert returns[:2, 0].abs().max() < 1e3  # episode before the terminal is isolated
    # Reference single-V GAE on [T, E] gives the same numbers.
    single, _ = gae(rewards, values[..., :1], next_value[..., :1], dones, .99, .95)
    torch.testing.assert_close(advantages, single.expand_as(advantages))


def test_popart_single_statistic_preserves_values_and_denormalizes():
    torch.set_num_threads(1); torch.manual_seed(1)
    model = DB5MAPPOPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x = model.critic_input(features(32))
    model.value(x).square().mean().backward(); optimizer.step()
    before = model.value(x).detach().clone()
    returns = torch.linspace(-200, 300, 256).reshape(256, 1, 1).expand(256, 1, 4)
    for _ in range(3):
        model.update_popart(returns.flatten(), optimizer, beta=0.9)
    torch.testing.assert_close(model.value(x), before, atol=1e-4, rtol=1e-4)
    assert model.value_mean.shape == model.value_std.shape == ()
    # beta**n -> 0: statistics reach the target scale; denormalization is exact.
    torch.testing.assert_close(model.value_mean, returns.mean(), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(model.value_std, returns.std(unbiased=False), rtol=1e-4, atol=1e-3)
    normalized = model.normalized_value(x)
    torch.testing.assert_close(normalized * model.value_std + model.value_mean, model.value(x))


def test_ppo_update_mappo_trains_both_networks():
    from scripts.train_db5 import update
    torch.set_num_threads(1); torch.manual_seed(7)
    model = DB5MAPPOPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    rollout = features(8, 2); rollout[..., 12] = 0
    obs = rollout[:, :, :4]
    with torch.no_grad():
        dist = torch.distributions.Categorical(logits=model(obs))
        actions = dist.sample(); logp = dist.log_prob(actions)
    actor, critic = model.actor[-1].weight.detach().clone(), model.critic[1].weight.detach().clone()
    adv = torch.randn(8, 2, 1).expand(8, 2, 4)
    metrics = update(model, optimizer, obs, actions, logp, adv, adv + 1, CFG, model.critic_input(rollout))
    assert np.isfinite(list(metrics.values())).all()
    assert {'losses/explained_variance', 'db5/advantage_std'} <= set(metrics)
    assert not torch.equal(actor, model.actor[-1].weight)
    assert not torch.equal(critic, model.critic[1].weight)
    with pytest.raises(ValueError, match='critic_inputs'):
        update(model, optimizer, obs, actions, logp, adv, adv, CFG, model.critic_input(rollout)[:, :1])


def test_export_carries_only_the_actor_and_matches_training_actions(tmp_path):
    from scripts.db5_runtime import export_policy
    torch.set_num_threads(1); torch.manual_seed(11)
    model = DB5MAPPOPolicy().eval()
    observations = [raw(i, 0.75) for i in range(1, 5)]
    x = torch.from_numpy(encode_raw(observations))
    path = Path(export_policy(model.export_module(), tmp_path / 'submission'))
    jit = torch.jit.load(str(path / 'policy.pt'))
    names = [name for name, _ in jit.named_parameters()]
    assert names and all(name.startswith('actor.') for name in names)
    with torch.no_grad():
        torch.testing.assert_close(jit(x), model(x))
        assert torch.equal(jit(x).argmax(-1), model(x).argmax(-1))
        assert x[torch.arange(4), model(x).argmax(-1)].min() == 1  # mask respected
    # The generated arena agent is the E8 one: same code path from raw observations.
    sys.path.insert(0, str(path))
    try:
        from agent import Agent
        assert Agent(path).act(observations) == model(x).argmax(-1).tolist()
    finally:
        sys.path.remove(str(path)); sys.modules.pop('agent', None); sys.modules.pop('db5_encoder', None)


def test_export_of_ippo_is_unchanged_e8_module():
    model = DB5Policy()
    assert model.export_module() is model


def test_checkpoint_restores_mappo_critic_popart_and_optimizer(tmp_path):
    from core.checkpoint import save_checkpoint, load_checkpoint
    torch.set_num_threads(1); torch.manual_seed(19)
    model = DB5MAPPOPolicy()
    optimizer = torch.optim.Adam(model.parameters())
    x = model.critic_input(features(4))
    model.value(x).square().mean().backward(); optimizer.step()
    model.update_popart(torch.arange(64.), optimizer)
    path = save_checkpoint(tmp_path, 2048, dict(model=model.state_dict(), optimizer=optimizer.state_dict()))
    bundle = load_checkpoint(path)
    restored = DB5MAPPOPolicy(); restored.load_state_dict(bundle['algorithm']['model'])
    restored_optimizer = torch.optim.Adam(restored.parameters())
    restored_optimizer.load_state_dict(bundle['algorithm']['optimizer'])
    torch.testing.assert_close(restored.value(x), model.value(x), atol=0, rtol=0)
    torch.testing.assert_close(restored.value_std, model.value_std, atol=0, rtol=0)
    for left, right in zip(optimizer.state.values(), restored_optimizer.state.values()):
        for key in left:
            torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
    with pytest.raises(RuntimeError):
        DB5Policy().load_state_dict(bundle['algorithm']['model'])  # weights never mix across arms


def test_goalkeeper_row_from_same_frame():
    observations = [raw(i, 0.3) for i in range(1, 5)]
    for o in observations:
        o['sticky_actions'] = np.ones(10)
    plain = encode_team(observations)
    team = encode_team(observations, goalkeeper=True)
    assert plain.shape == (4, 133) and team.shape == (5, 133)
    np.testing.assert_array_equal(team[:4], plain)
    keeper = team[4]
    # Sorted-key layout: player block 72:91 = pos 72:74, role onehot 77:87, dribble 89, sprint 90.
    np.testing.assert_allclose(keeper[72:74], [-0.95, 0])
    assert keeper[77] == 1 and keeper[78:87].sum() == 0
    assert keeper[89] == keeper[90] == 0  # dribble/sprint of the keeper are unknown -> zero
    assert plain[0, 89] == plain[0, 90] == 1


def test_config_yaml_selects_critic(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = ("import sys, scripts.train_db5 as t; "
              "t.lock_run = lambda run: __import__('contextlib').nullcontext(); "
              "t.train = lambda args: print(args.critic, args.critic_goalkeeper, args.seed, args.run); "
              "sys.argv = ['x'] + sys.argv[1:]; t.main()")
    def call(*argv):
        return subprocess.run([sys.executable, '-c', script, *argv], cwd=root, capture_output=True, text=True)
    out = call('--config', 'configs/frente_b/mappo.yml', '--run', str(tmp_path / 'm'))
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[:2] == ['mappo', 'True']
    out = call('--config', 'configs/frente_b/ippo.yml', '--run', str(tmp_path / 'i'))
    assert out.stdout.split()[:2] == ['ippo', 'False'], out.stderr
    out = call('--critic', 'ippo', '--critic-goalkeeper', '--run', str(tmp_path / 'x'))
    assert out.returncode != 0
