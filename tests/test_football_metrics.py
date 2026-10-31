import numpy as np
from core.football_metrics import FootballRewardMetrics


def test_components_ignore_autoreset_and_restore_only_completed_episodes():
    tracker = FootballRewardMetrics(2)
    rewards = np.array([.1, 1.5])
    tracker.update(rewards, {'score_reward': [0, 1], '_score_reward': [True, True]}, [False, True])
    np.testing.assert_array_equal(rewards, [.1, 1.5])
    assert tracker.metrics()['football/scoring_mean_last100'] == 1
    assert tracker.metrics()['football/bonus_mean_last100'] == .5
    tracker.update([-.9, 0], {'score_reward': [-1, 0], '_score_reward': [True, False]}, [True, False])
    assert tracker.steps == 3
    assert tracker.metrics()['football/scoring_mean_last100'] == 0
    np.testing.assert_allclose(tracker.metrics()['football/bonus_mean_last100'], .35)
    tracker.update([.1, 0], {'score_reward': [0, 0]}, [False, False])
    restored = FootballRewardMetrics(2)
    restored.load_state_dict(tracker.state_dict())
    assert restored.metrics() == tracker.metrics()
    np.testing.assert_array_equal(restored.bonus, [0, 0])
    restored.update([-1, 0], {'score_reward': [-1, 0]}, [True, False])
    assert restored.recent_bonus[-1] == 0


def test_non_football_info_produces_no_metrics():
    tracker = FootballRewardMetrics(1)
    tracker.update([1], {}, [True])
    assert tracker.metrics() == {}
    tracker.load_state_dict({})
    assert tracker.metrics() == {}
