"""Regression checks for time limits, durable writes and pause/resume."""
import json

import pytest
import torch
import gymnasium as gym

from algorithms.ppo import Args, PPO, bootstrap_time_limits, compute_gae
from core.checkpoint import latest_checkpoint_path, load_checkpoint, save_checkpoint


def test_timeout_bootstraps_final_observation_without_leaking_next_episode():
    reward = bootstrap_time_limits(
        torch.tensor([1., 1., 1.]), torch.tensor([10., 10., 10.]),
        torch.tensor([False, True, True]), torch.tensor([True, False, True]), .9)
    torch.testing.assert_close(reward, torch.tensor([10., 1., 1.]))
    advantages, _ = compute_gae(reward[None], torch.tensor([[2., 2., 2.]]),
                                torch.zeros(1, 3), torch.full((3,), 999.),
                                torch.ones(3), .9, .95)
    torch.testing.assert_close(advantages, torch.tensor([[8., -1., -1.]]))


def test_failed_checkpoint_write_keeps_previous_file(tmp_path, monkeypatch):
    target = save_checkpoint(tmp_path, 10, {"value": 1})
    original = target.read_bytes()

    def broken_save(bundle, stream):
        stream.write(b"incomplete")
        raise OSError("simulated disk failure")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError):
        save_checkpoint(tmp_path, 10, {"value": 2})
    assert target.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def make_small_ppo(monkeypatch, tmp_path, resume=None):
    monkeypatch.chdir(tmp_path)
    # In-process vectorization avoids simulator installation and subprocess
    # startup. It retains the same NEXT_STEP autoreset contract as production.
    def vector_env(**kwargs):
        return gym.vector.SyncVectorEnv([
            lambda: gym.wrappers.RecordEpisodeStatistics(gym.make("CartPole-v1", max_episode_steps=5))
        ]), 1
    monkeypatch.setattr("algorithms.ppo.build_vector_envs", vector_env)
    args = Args(env_id="CartPole-v1", exp_name="resume_test", num_envs=1,
                total_timesteps=48, cuda=False, track=False, save_model=True,
                checkpoint_every=16, checkpoints_to_keep=5,
                network_kwargs={"hidden_layers_size": 16})
    args.ppo.num_steps = 16
    args.ppo.num_minibatches = 2
    args.ppo.update_epochs = 1
    algo = PPO(args, resume)
    algo.initialize()
    return algo


def test_pause_and_resume_preserve_model_optimizer_and_history(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    first = make_small_ppo(monkeypatch, tmp_path)
    (first.run_dir / "STOP").touch()
    try:
        first.train()
    finally:
        first.envs.close()
    saved = load_checkpoint(latest_checkpoint_path(first.run_dir))
    assert saved["global_step"] == 16
    assert saved["algorithm"]["last_iteration"] == 1
    assert json.loads((first.run_dir / "status.json").read_text())["state"] == "paused"
    assert not (first.run_dir / "STOP").exists()
    resumed = make_small_ppo(monkeypatch, tmp_path, first.run_dir)
    for key, value in resumed.agent.state_dict().items():
        torch.testing.assert_close(value, saved["algorithm"]["agent_state_dict"][key])
    for key, values in resumed.optimizer.state_dict()["state"].items():
        for field, value in values.items():
            expected = saved["algorithm"]["optimizer_state_dict"]["state"][key][field]
            torch.testing.assert_close(value, expected)
    assert resumed.global_step == 16
    assert resumed.num_updates == first.num_updates
    assert resumed.env_steps == first.env_steps
    # Final evaluation runs through the real single-env evaluation path.
    try:
        resumed.train()
    finally:
        resumed.envs.close()
    final = load_checkpoint(latest_checkpoint_path(first.run_dir))
    assert final["global_step"] == 48
    assert final["algorithm"]["last_iteration"] == 3
    assert (first.run_dir / "model.pt").is_file()
    assert (first.run_dir / "final_evaluation.json").is_file()
    assert json.loads((first.run_dir / "status.json").read_text())["state"] == "completed"
    rows = [json.loads(line) for line in (first.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert rows and rows[-1]["global_step"] == 48
    assert final["algorithm"]["env_steps"] < 48  # autoreset dummy steps excluded


def test_wall_clock_saves_without_step_schedule(monkeypatch, tmp_path):
    algo = make_small_ppo(monkeypatch, tmp_path)
    algo.checkpoint_every = 0
    algo.args.ppo.checkpoint_interval_seconds = 1e-9
    algo.args.save_model = False
    try:
        algo.train()
    finally:
        algo.envs.close()
    assert {p.name for p in algo.run_dir.glob("checkpoint_gs*.pt")} == {
        "checkpoint_gs16.pt", "checkpoint_gs32.pt", "checkpoint_gs48.pt"}


def test_monitor_handles_partial_rows_and_resumed_history(tmp_path):
    from scripts.monitor_training import read_run
    (tmp_path / "status.json").write_text(json.dumps({"global_step": 20}))
    (tmp_path / "metrics.jsonl").write_text(
        '{"global_step": 10, "x": 1}\n{"global_step": 20, "x": 2}\n'
        '{"global_step": 30, "x": 3}\n{"global_step": 20, "x": 4}\n{"glo')
    data = read_run(tmp_path)
    assert data["metrics"] == [{"global_step": 10, "x": 1}, {"global_step": 20, "x": 4}]


def test_policy_traces_for_cpu_inference():
    from types import SimpleNamespace
    from networks.discrete_actor_critic import DiscreteActorCritic
    from scripts.export_submission import _GreedyPolicy
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-1, 1, (115,)),
                             single_action_space=gym.spaces.Discrete(19))
    model = DiscreteActorCritic(spaces, hidden_layers_size=64).eval()
    observations = torch.randn(20, 115)
    with torch.no_grad():
        traced = torch.jit.trace(_GreedyPolicy(model), observations[:1])
        assert torch.equal(traced(observations), model.act(observations, deterministic=True))
