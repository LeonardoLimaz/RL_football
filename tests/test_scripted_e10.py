"""Regras do agente de regras v2: chuta, passa sob pressão, desvia, apoia e vai à bola."""
import numpy as np

from scripts.scripted_e10 import decide_one


def obs(me=(0.30, 0.0), mates=((0.55, 0.0),), rivals=((0.34, 0.06),), ball=None, owner=(0, 1), active=1):
    left = [[-1.0, 0.0], list(me)] + [list(m) for m in mates]
    right = [[1.0, 0.0]] + [list(r) for r in rivals]
    return dict(active=active, ball=list(ball if ball is not None else (me[0], me[1], 0.1)),
                ball_owned_team=owner[0], ball_owned_player=owner[1],
                left_team=left, right_team=right,
                left_team_roles=[0] + [9] * (len(left) - 1), right_team_roles=[0] + [9] * len(rivals))


def test_shoots_near_the_goal():
    assert decide_one(obs(me=(0.75, 0.0), mates=(), rivals=())) == 12


def test_passes_forward_to_an_open_teammate_when_pressed():
    assert decide_one(obs()) == 9                      # companheiro livre 0,25 à frente: passe curto
    assert decide_one(obs(mates=((0.80, 0.0),))) == 11  # longe: passe longo


def test_does_not_pass_to_a_marked_teammate_or_through_a_defender():
    assert decide_one(obs(rivals=((0.34, 0.06), (0.56, 0.02)))) not in (9, 10, 11)   # companheiro marcado
    assert decide_one(obs(rivals=((0.34, 0.01), (0.42, 0.0)))) not in (9, 10, 11)   # rival na linha do passe


def test_does_not_pass_backwards_and_keeps_carrying():
    action = decide_one(obs(mates=((0.20, 0.0),)))
    assert 1 <= action <= 8


def test_free_carrier_runs_towards_the_goal_and_dodges_a_defender_ahead():
    assert decide_one(obs(rivals=())) == 5             # direita
    action = decide_one(obs(rivals=((0.37, 0.0),), mates=()))
    assert action in (4, 6)                            # desvia pela diagonal em vez de ir de frente


def test_supports_a_carrying_teammate_and_chases_a_loose_ball():
    support = obs(me=(0.20, 0.0), mates=((0.40, 0.0),), rivals=(), ball=(0.40, 0.0, 0.1), owner=(0, 2), active=1)
    assert decide_one(support) in (4, 5, 6)            # sobe, à frente do portador
    loose = obs(me=(0.20, 0.0), mates=(), rivals=(), ball=(0.30, 0.0, 0.1), owner=(-1, -1))
    assert decide_one(loose) == 5
