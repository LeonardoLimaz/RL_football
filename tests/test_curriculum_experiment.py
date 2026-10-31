import json
from pathlib import Path

import pytest
import torch

from algorithms.ppo import PPOConfig, scheduled_learning_rate
from core.checkpoint import latest_checkpoint_path, load_checkpoint
from scripts.compare_football_models import make_schedule
from scripts.run_curriculum_experiment import transfer_training_state, experiment_lock, write_json
from scripts.summarize_model_comparison import paired_effect
from tests.test_football_training import make_small_ppo


def test_shared_lr_matches_one_continuous_run_and_resume():
    cfg = PPOConfig(learning_rate=.00025, lr_schedule_steps=2097152)
    budgets = [262144, 524288, 1310720]
    offset = 0
    for budget in budgets:
        cfg.lr_schedule_offset = offset
        for step in (0, 1024, budget - 1024):
            expected = cfg.learning_rate * (1 - (offset + step) / sum(budgets))
            assert scheduled_learning_rate(cfg, budget, step) == pytest.approx(expected)
        offset += budget
    with pytest.raises(ValueError):
        scheduled_learning_rate(cfg, 2097152, 0)
    normal = PPOConfig()
    assert scheduled_learning_rate(normal, 2048, 1024) == normal.learning_rate / 2


def test_warm_start_copies_weights_and_adam_without_old_counters(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    source = make_small_ppo(monkeypatch, tmp_path)
    (source.run_dir / 'STOP').touch()
    try:
        source.train()
    finally:
        source.envs.close()
    checkpoint = latest_checkpoint_path(source.run_dir).resolve()
    expected = load_checkpoint(checkpoint)
    destination_root = tmp_path / 'destination'
    destination_root.mkdir()
    destination = make_small_ppo(monkeypatch, destination_root)
    try:
        rng = torch.get_rng_state().clone()
        transfer_training_state(destination, checkpoint)
        assert torch.equal(torch.get_rng_state(), rng)
        assert destination.global_step == destination.env_steps == destination.num_updates == 0
        for key, value in destination.agent.state_dict().items():
            torch.testing.assert_close(value, expected['algorithm']['agent_state_dict'][key])
        for key, values in destination.optimizer.state_dict()['state'].items():
            for field, value in values.items():
                torch.testing.assert_close(value, expected['algorithm']['optimizer_state_dict']['state'][key][field])
        (destination.run_dir / 'STOP').touch()
        destination.train()
        saved = load_checkpoint(latest_checkpoint_path(destination.run_dir))
        assert saved['global_step'] == 16
        assert saved['algorithm']['num_updates'] > 0
        assert (destination.run_dir / 'initialization.json').exists()
    finally:
        destination.envs.close()


def test_schedule_keeps_pairs_and_reference_separate():
    tasks = make_schedule(seed_start=2026103000, baseline='direct', candidate='curriculum', reference='E2')
    assert len(tasks) == len({t['id'] for t in tasks}) == 280
    for seed in range(2026103000, 2026103020):
        group = [t for t in tasks if t['env_seed'] == seed]
        assert len(group) == 14
        for opponent in ('random', 'builtin', 'E2'):
            assert {(t['variant'], t['side']) for t in group if t['opponent'] == opponent} == {
                ('direct', 'left'), ('direct', 'right'), ('curriculum', 'left'), ('curriculum', 'right')}
    assert len(make_schedule()) == 200


def test_paired_summary_uses_configured_labels():
    rows = [dict(env_seed=seed, variant=label, goals_for=gf, goals_against=0)
            for seed in range(20) for label, gf in [('direct', 0), ('curriculum', 1)] for side in range(2)]
    effect = paired_effect(rows, 'goal_difference', 'direct', 'curriculum')
    assert effect['candidate_minus_baseline'] == effect['ci95_low'] == effect['ci95_high'] == 1


def test_experiment_lock_releases_and_rejects_second_writer(tmp_path):
    with experiment_lock(tmp_path):
        with pytest.raises(OSError):
            with experiment_lock(tmp_path):
                pass
    with experiment_lock(tmp_path):
        pass


def test_experiment_monitor_tracks_phase_and_global_pause(tmp_path):
    from scripts.monitor_training import read_run
    stage = tmp_path / 'phase'
    stage.mkdir()
    write_json(stage / 'status.json', dict(state='running', global_step=1024))
    write_json(tmp_path / 'experiment_status.json', dict(active_run=stage.as_posix(), state='paused'))
    result = read_run(tmp_path)
    assert result['experiment']['state'] == 'paused'
    assert result['status']['global_step'] == 1024
