import numpy as np
from scripts.collect_role_switch import paired_targets
from scripts.defensive_cover import AfterLoss


def observations(owner, order=(1, 2, 3, 4), ball_x=-.65):
    positions = np.array([[-.98,0], [ball_x+.035,0], [ball_x-.09,.01], [.3,.2], [-.2,-.2]])
    return [dict(active=i, ball_owned_team=owner, game_mode=0, left_team_roles=[0,1,5,7,9],
                 left_team=positions, ball=np.array([ball_x,0,0]), sticky_actions=[0]*10) for i in order]


def test_defender_in_front_closes_and_trailing_player_covers():
    coach = AfterLoss()
    assert paired_targets(observations(0),coach) is None
    old,new = paired_targets(observations(1),coach)
    # Both old labels retreat left. The player in front now steps toward the dribbler.
    assert old == [1,1,-1,-1]
    assert new == [1,5,-1,-1]
    _, reordered = paired_targets(observations(1,(4,2,1,3)),coach)
    assert reordered == [-1,5,1,-1]
    assert paired_targets(observations(1,ball_x=-.2),coach) is None
    restart = observations(1)
    restart[0]['game_mode']=3
    assert paired_targets(restart,coach) is None
    assert paired_targets(observations(1),coach) is None
