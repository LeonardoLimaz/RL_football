"""PPO health diagnostics shared by the DB5 trainers.

``explained_variance`` is the early-warning signal for critic collapse:
1 means the critic explains all variance in the returns, 0 is no better than
a constant, and negative means it is worse than predicting the mean.
"""
import torch


def explained_variance(predicted, target):
    """1 - Var(target - predicted) / Var(target); None when target is constant
    (None, not NaN, so the JSONL metrics stay valid JSON)."""
    predicted, target = predicted.detach().flatten().float(), target.detach().flatten().float()
    variance = target.var(unbiased=False)
    if variance < 1e-12:
        return None
    return float(1.0 - (target - predicted).var(unbiased=False) / variance)
