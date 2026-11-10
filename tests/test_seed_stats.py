import json
import math

import numpy as np
import pytest
import torch

from core.ppo_diagnostics import explained_variance
from core.seed_stats import bootstrap_ci, iqm, paired_difference, summarize
from scripts.aggregate_seeds import aggregate, markdown, seed_metric


def test_iqm_known_values():
    assert iqm([1, 2, 3, 4]) == 2.5
    assert iqm([5]) == 5.0
    assert iqm([1, 2, 3, 4, 5]) == pytest.approx(3.0)
    assert iqm([0, 1, 2, 3, 100]) == pytest.approx(2.0)  # outlier-robust
    assert iqm(range(1, 9)) == pytest.approx(4.5)


def test_iqm_rejects_empty():
    with pytest.raises(ValueError):
        iqm([])


def test_bootstrap_is_deterministic_and_brackets_the_estimate():
    values = [0.1, 0.2, 0.25, 0.3, 0.5, 0.35, 0.15]
    a = bootstrap_ci(values, n_boot=2000, seed=3)
    assert a == bootstrap_ci(values, n_boot=2000, seed=3)
    assert a[0] <= iqm(values) <= a[1]


def test_summarize_and_paired_difference():
    s = summarize([1, 2, 3, 4, 5], n_boot=500)
    assert s['n'] == 5 and s['min'] == 1 and s['max'] == 5
    d = paired_difference([3, 4, 5, 6, 7], [1, 2, 3, 4, 5], n_boot=500)
    assert d['iqm'] == pytest.approx(2.0) and d['ci95'] == [2.0, 2.0]
    with pytest.raises(ValueError):
        paired_difference([1, 2], [1, 2, 3])


def test_explained_variance():
    target = torch.linspace(-1, 1, 100)
    assert explained_variance(target, target) == pytest.approx(1.0)
    assert explained_variance(torch.zeros(100) + target.mean(), target) == pytest.approx(0.0, abs=1e-6)
    assert explained_variance(-target, target) < 0  # worse than a constant
    assert explained_variance(target, torch.ones(100)) is None  # constant target
    json.dumps({'v': explained_variance(target, torch.ones(100))}, allow_nan=False)


def summary(wins, draws, games, gf, ga):
    return {'builtin': dict(games=games, wins=wins, draws=draws, goals_for=gf, goals_against=ga)}


def test_seed_metrics():
    s = summary(4, 15, 40, 30, 58)
    assert seed_metric(s, 'builtin', 'win_rate') == pytest.approx(0.1)
    assert seed_metric(s, 'builtin', 'score') == pytest.approx((4 + 7.5) / 40)
    assert seed_metric(s, 'builtin', 'goal_diff') == pytest.approx(-0.7)
    with pytest.raises(ValueError):
        seed_metric(s, 'builtin', 'nope')


def write(tmp_path, name, rows):
    paths = []
    for i, row in enumerate(rows):
        p = tmp_path / f'{name}{i}.json'
        p.write_text(json.dumps(row))
        paths.append(str(p))
    return paths


def test_aggregate_flags_few_seeds_and_requires_equal_sets(tmp_path):
    a = write(tmp_path, 'a', [summary(w, 10, 40, 20, 30) for w in (4, 5, 6)])
    b = write(tmp_path, 'b', [summary(w, 10, 40, 25, 30) for w in (8, 9, 10)])
    result = aggregate({'direct': a, 'curriculum': b}, 'builtin', 'win_rate', n_boot=300)
    assert result['seeds'] == 3 and 'exploratory' in result['warning']
    assert result['paired_vs_first']['curriculum']['iqm'] == pytest.approx(0.1)
    assert 'WARNING' in markdown(result)
    with pytest.raises(ValueError):
        aggregate({'direct': a, 'curriculum': b[:2]}, 'builtin', 'win_rate')


def test_aggregate_no_warning_with_enough_seeds(tmp_path):
    a = write(tmp_path, 'a', [summary(w, 10, 40, 20, 30) for w in range(2, 7)])
    result = aggregate({'x': a}, 'builtin', 'score', n_boot=200)
    assert result['warning'] is None and math.isfinite(result['variants']['x']['iqm'])


@pytest.mark.parametrize('module', ['scripts.train_db5', 'scripts.train_db5_attack'])
def test_trainer_update_reports_explained_variance(module):
    import importlib
    from networks.db5_ippo import DB5Policy
    trainer = importlib.import_module(module)
    torch.manual_seed(0)
    model = DB5Policy()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    obs = torch.randn(4, 2, 4, 133); obs[..., :19] = 1
    actions = torch.randint(0, 19, (4, 2, 4))
    with torch.no_grad():
        old_logp = torch.distributions.Categorical(logits=model(obs.reshape(-1, 133))).log_prob(actions.flatten()).reshape(4, 2, 4)
    advantages, returns = torch.randn(4, 2, 4), torch.randn(4, 2, 4) * 5
    cfg = dict(epochs=1, minibatch=16, clip=0.2, value_coef=1.0, entropy_coef=0.01,
               max_grad_norm=0.5, target_kl=10.0)
    metrics = trainer.update(model, optimizer, obs, actions, old_logp, advantages, returns, cfg)
    assert 'losses/explained_variance' in metrics
    assert metrics['losses/explained_variance'] is None or math.isfinite(metrics['losses/explained_variance'])
    json.dumps(metrics, allow_nan=False)
