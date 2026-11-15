import pytest

from core.curriculum import FULL_GAME, CurriculumConfig, CurriculumController, next_is_exercise

CFG = CurriculumConfig(window=4, min_episodes=4, retention_window=3, advance_rate=.75,
                       regress_rate=.25, retention_drop=1.0)


def ex(controller, scored, n=1, step=0):
    out = None
    for _ in range(n):
        out = controller.observe(dict(scenario=controller.scenario, score=[int(scored), 0]), step) or out
    return out


def full(controller, diff, n=1, step=0):
    out = None
    for _ in range(n):
        out = controller.observe(dict(scenario=FULL_GAME, score=[max(diff, 0), max(-diff, 0)]), step) or out
    return out


def test_config_validation():
    for bad in (dict(full_fraction=1.0), dict(full_fraction=0), dict(window=5, min_episodes=4),
                dict(advance_rate=.2, regress_rate=.3), dict(phases=()), dict(retention_window=0)):
        with pytest.raises(ValueError):
            CurriculumConfig(**bad).validate()


def test_no_decision_before_min_episodes_and_advance_with_reason():
    c = CurriculumController(CFG)
    assert ex(c, 1, 3) is None and c.phase == 0
    event = ex(c, 1, 1, step=999)
    assert event['reason'] == 'advance' and event['to_phase'] == 1 and event['scoring_rate'] == 1.0
    assert event['global_step'] == 999 and c.scenario == 'e10_approach'
    assert c.transitions == [event]


def test_windows_restart_after_transition():
    c = CurriculumController(CFG)
    ex(c, 1, 4)
    assert c.phase == 1
    assert ex(c, 1, 3) is None          # needs min_episodes in the NEW phase
    assert ex(c, 1, 1)['to_phase'] == 2


def test_last_phase_never_advances_and_phase_zero_never_regresses():
    c = CurriculumController(CFG)
    assert ex(c, 0, 8) is None and c.phase == 0   # too hard but nowhere to go
    c.phase = len(CFG.phases) - 1
    c._reset_windows()
    assert ex(c, 1, 8) is None and c.phase == len(CFG.phases) - 1


def test_regress_when_exercise_too_hard():
    c = CurriculumController(CFG)
    ex(c, 1, 4)                          # -> phase 1
    event = ex(c, 0, 4)
    assert event['reason'] == 'exercise_too_hard' and c.phase == 0


def test_retention_drop_regresses_with_baseline_evidence():
    c = CurriculumController(CFG)
    full(c, 0, 3)                         # baseline = 0.0, fixed once
    assert c.baseline == 0.0
    ex(c, 1, 4)                           # phase 1
    event = full(c, -3, 3)
    assert event['reason'] == 'retention_drop' and c.phase == 0
    assert event['baseline'] == 0.0 and event['full_goal_diff'] == -3
    full(c, 5, 3)
    assert c.baseline == 0.0              # baseline never moves


def test_no_retention_regression_in_phase_zero_or_within_margin():
    c = CurriculumController(CFG)
    full(c, 0, 3)
    assert full(c, -9, 3) is None         # phase 0
    ex(c, 1, 4)
    assert full(c, -1, 3) is None         # drop of exactly 1.0 is not "more than"


def test_stale_episode_from_previous_phase_is_ignored():
    c = CurriculumController(CFG)
    ex(c, 1, 4)
    assert c.observe(dict(scenario='e10_finish', score=[1, 0])) is None
    assert c._exercise_in_phase == 0


def test_state_roundtrip_resumes_identically():
    a = CurriculumController(CFG)
    full(a, 0, 3); ex(a, 1, 4); ex(a, 1, 2); full(a, -1, 2)
    b = CurriculumController(CFG)
    b.load_state_dict(a.state_dict())
    assert b.state_dict() == a.state_dict()
    assert ex(a, 1, 2) == ex(b, 1, 2)
    assert a.state_dict() == b.state_dict()


def test_load_rejects_changed_config():
    a = CurriculumController(CFG)
    with pytest.raises(ValueError):
        CurriculumController(CurriculumConfig(window=5, min_episodes=5)).load_state_dict(a.state_dict())


def test_step_share_mixing_is_deterministic_and_hits_target():
    full_steps = exercise_steps = 0
    for _ in range(200):
        if next_is_exercise(full_steps, exercise_steps, .5):
            exercise_steps += 400
        else:
            full_steps += 3000
    assert full_steps / (full_steps + exercise_steps) == pytest.approx(.5, abs=.05)
    assert not next_is_exercise(0, 0, .5)  # always start with a full game
