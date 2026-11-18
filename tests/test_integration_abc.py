import torch

from core.checkpoint import save_checkpoint
from networks.db5_ippo import DB5Policy
from networks.db5_mappo import DB5MAPPOPolicy
from scripts.integration_abc import PACKAGE, assess, fixed_pool, initialize_actor


def test_bc_transfer_preserves_action_logits_and_new_central_critic(tmp_path):
    source = DB5Policy()
    checkpoint = save_checkpoint(tmp_path, 0, dict(config={'kind': 'bc'}, model=source.state_dict()))
    target = DB5MAPPOPolicy()
    before = target.critic[0].weight.detach().clone()
    initialize_actor(target, checkpoint)
    features = torch.randn(4, 133)
    features[:, :19] = torch.randint(0, 2, (4, 19)).float()
    features[:, 0] = 1
    torch.testing.assert_close(source(features), target(features), rtol=0, atol=0)
    assert torch.equal(target.critic[0].weight, before)


def test_both_critics_use_frozen_pool_and_separate_test_games(tmp_path, monkeypatch):
    from scripts import evaluate_population
    calls = []
    monkeypatch.setattr(evaluate_population, 'evaluate', lambda *args: calls.append(args))
    pool = fixed_pool()
    assert [p for _, p in pool] == [.5, .25, .25]
    cfg = dict(fixed_pool=dict(pool), eval_seeds=4, final_eval_seeds=12, workers=4)
    for final in (False, True):
        assess(tmp_path, 'candidate', cfg, 0, None, final, RuntimeError)
    validation, test = calls
    assert validation[1] == list(dict(pool))
    assert test[1] == validation[1] + ['random', 'arena/template', (PACKAGE / 'agent').as_posix()]
    assert len(test[2]) == 12 and set(validation[2]).isdisjoint(test[2])
