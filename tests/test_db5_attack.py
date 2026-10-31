import numpy as np
import pytest
from core.db5_attack_reward import attack_potential, shaping_reward, entropy_coefficient


def state(x=0., y=0., owner=0, mode=0):
    return dict(ball=[x,y,0],ball_owned_team=owner,game_mode=mode)


def test_progress_and_possession_have_bounded_signals():
    assert shaping_reward(state(-.5),state(.5),False)>0
    assert shaping_reward(state(.5),state(-.5),False)<0
    assert shaping_reward(state(.5),state(.5,owner=1),False)<0
    assert shaping_reward(state(.5,owner=1),state(.5),False)>0
    for x in np.linspace(-1.5,1.5,9):
        for y in np.linspace(-.6,.6,9):
            assert 0 <= attack_potential(state(x,y)) <= 1


def test_no_farming_by_round_trip_or_final_possession():
    gamma=.9995
    trajectory=[state(-.5),state(.5),state(.5,owner=-1),state(-.5),state(.7)]
    discounted=sum(gamma**i*shaping_reward(a,b,i==len(trajectory)-2)
                   for i,(a,b) in enumerate(zip(trajectory,trajectory[1:])))
    assert discounted == pytest.approx(-2*attack_potential(trajectory[0]))
    # Also independent of endpoint position when the game ends.
    assert shaping_reward(state(.2),state(1.),True)==shaping_reward(state(.2),state(-1.),True)


def test_entropy_schedule_and_frozen_population():
    from scripts.train_db5_attack import opponent_pool, FROZEN_POOL
    assert entropy_coefficient(0,100,'attack') == .01
    assert entropy_coefficient(50,100,'attack') == pytest.approx(.001)
    assert entropy_coefficient(100,100,'attack') == pytest.approx(.001)
    assert entropy_coefficient(100,100,'control') == .01
    assert opponent_pool(['different_policy'],'irrelevant')==FROZEN_POOL
    assert sum(p for _,p in FROZEN_POOL)==1
