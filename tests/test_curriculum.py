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
    assert ex(c, 1, 3) is None  # precisa de min_episodes na fase NOVA
    assert ex(c, 1, 1)['to_phase'] == 2


def test_last_phase_never_advances_and_phase_zero_never_regresses():
    c = CurriculumController(CFG)
    assert ex(c, 0, 8) is None and c.phase == 0  # difícil demais, mas não há para onde recuar
    c.phase = len(CFG.phases) - 1
    c._reset_windows()
    assert ex(c, 1, 8) is None and c.phase == len(CFG.phases) - 1


def test_regress_when_exercise_too_hard():
    c = CurriculumController(CFG)
    ex(c, 1, 4)  # -> fase 1
    event = ex(c, 0, 4)
    assert event['reason'] == 'exercise_too_hard' and c.phase == 0


def test_retention_drop_regresses_with_baseline_evidence():
    c = CurriculumController(CFG)
    full(c, 0, 3)  # linha de base = 0,0, fixada uma vez
    assert c.baseline == 0.0
    ex(c, 1, 4)  # fase 1
    event = full(c, -3, 3)
    assert event['reason'] == 'retention_drop' and c.phase == 0
    assert event['baseline'] == 0.0 and event['full_goal_diff'] == -3
    full(c, 5, 3)
    assert c.baseline == 0.0  # a linha de base nunca muda


def test_no_retention_regression_in_phase_zero_or_within_margin():
    c = CurriculumController(CFG)
    full(c, 0, 3)
    assert full(c, -9, 3) is None  # fase 0
    ex(c, 1, 4)
    assert full(c, -1, 3) is None  # uma queda de exatamente 1,0 não é "mais que"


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
    assert not next_is_exercise(0, 0, .5)  # sempre começa com um jogo completo


def simulate_batches(jitter, stagger, workers=4, windows=40, window_steps=16384, seed=0):
    """Parcela de passos de exercício por janela global, reproduzindo a regra de mistura do coletor."""
    import numpy as np
    shares = np.zeros(windows); totals = np.zeros(windows)
    for w in range(workers):
        rng = np.random.default_rng(seed + 1000 * w)
        full_steps, ex_steps = (stagger * w if stagger else 0), 0
        t = 0
        while t < windows * window_steps // workers:
            j = float(rng.uniform(-jitter, jitter)) if jitter else 0.0
            if next_is_exercise(full_steps, ex_steps, .5, j):
                n = int(rng.integers(20, 100)); ex_steps += n; kind = 1
            else:
                n = int(rng.integers(2500, 3001)); full_steps += n; kind = 0
            k = min(windows - 1, t * workers // window_steps)
            shares[k] += n * kind; totals[k] += n; t += n
    return shares / np.maximum(totals, 1)


def test_stagger_halves_the_batch_composition_swing():
    # Coletores em sincronia alternam juntos: a parcela de exercício de uma janela oscila
    # entre ~25% e ~75% (piloto do E10, seed 97). Uma vantagem inicial por coletor mantém
    # a parcela de longo prazo em 50% e reduz a oscilação à metade.
    import numpy as np
    amp = lambda **kw: float(np.mean([np.ptp(simulate_batches(seed=7 * k, windows=16, **kw)) for k in range(8)]))
    mean = lambda **kw: float(np.mean([simulate_batches(seed=7 * k, windows=16, **kw).mean() for k in range(8)]))
    assert amp(jitter=0.0, stagger=0) > .4
    assert amp(jitter=0.0, stagger=1500) < .35
    assert mean(jitter=0.0, stagger=1500) == pytest.approx(.5, abs=.06)


V2 = CurriculumConfig.v2()


def test_v2_config_is_valid_and_per_phase():
    V2.validate()
    assert V2.advance_threshold(0) == .40 and V2.advance_threshold(1) == .20
    assert CurriculumConfig().advance_threshold(0) == .60 and CurriculumConfig().advance_threshold(1) == .60
    with pytest.raises(ValueError):
        CurriculumConfig(advance_rates=(.4,)).validate()  # precisa de len(phases) - 1 = 2 entradas
    with pytest.raises(ValueError):
        CurriculumConfig(regress_zero_episodes=-1).validate()


def test_v2_advances_with_the_lower_per_phase_rates():
    c = CurriculumController(V2)
    for k in range(40):
        c.observe(dict(scenario='e10_finish', score=[int(k < 17), 0]))  # 17/40 = 0,425 >= 0,40
    assert c.phase == 1 and c.transitions[-1]['reason'] == 'advance'
    for k in range(40):
        c.observe(dict(scenario='e10_approach', score=[int(k < 8), 0]))  # 8/40 = 0,20 >= 0,20
    assert c.phase == 2
    old = CurriculumController(CurriculumConfig())
    for k in range(40):
        old.observe(dict(scenario='e10_finish', score=[int(k < 17), 0]))
    assert old.phase == 0  # o v1 não avançaria com 0,425


def test_v2_regresses_only_after_80_goalless_episodes_and_logs_why():
    c = CurriculumController(V2)
    c.phase = 1
    c._reset_windows()
    event = None
    for i in range(79):
        assert c.observe(dict(scenario='e10_approach', score=[0, 0])) is None  # 40 sem gol não bastam no v2
    event = c.observe(dict(scenario='e10_approach', score=[0, 0]))
    assert event['reason'] == 'exercise_no_goals' and event['goalless_episodes'] == 80 and c.phase == 0


def test_v2_a_single_goal_resets_the_goalless_count():
    c = CurriculumController(V2)
    c.phase = 1
    c._reset_windows()
    for i in range(70):
        c.observe(dict(scenario='e10_approach', score=[0, 0]))
    c.observe(dict(scenario='e10_approach', score=[1, 0]))
    for i in range(40):
        assert c.observe(dict(scenario='e10_approach', score=[0, 0])) is None
    assert c.phase == 1


def test_v2_state_roundtrip():
    a = CurriculumController(V2)
    for i in range(30):
        a.observe(dict(scenario='e10_finish', score=[i % 5 == 0, 0]))
    b = CurriculumController(V2)
    b.load_state_dict(a.state_dict())
    assert b.state_dict() == a.state_dict()
