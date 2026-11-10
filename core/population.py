"""Opponent probabilities for a fixed roster, optionally with recent self-play."""
import math


def distribution(base, scores=None, recent=()):
    if not base or any(not math.isfinite(p) or p <= 0 for p in base.values()) or not math.isclose(sum(base.values()),1):
        raise ValueError('Base probabilities must be positive and sum to one')
    p = dict(base)
    if scores is not None:
        if scores.keys() != base.keys() or any(not math.isfinite(v) or not 0<=v<=1 for v in scores.values()):
            raise ValueError('A complete, bounded score panel is required')
        u = {i:b*(.05+(1-scores[i])**2) for i,b in base.items()}
        total = sum(u.values())
        p = {i:.5*b+.5*u[i]/total for i,b in base.items()}
    if recent:
        if len(set(recent)) != len(recent) or set(recent).intersection(base):
            raise ValueError('Duplicate roster entry')
        p = {i:.8*w for i,w in p.items()}
        p.update({i:.2/len(recent) for i in recent})
    return p
