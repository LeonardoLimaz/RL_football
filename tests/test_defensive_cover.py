import numpy as np

from scripts.defensive_cover import AfterLoss


def frame(owner, positions=None, order=(1, 2, 3, 4), mode=0):
    if positions is None:
        positions = [[-.99, 0], [.04, 0], [-.12, .08], [.5, .3], [.6, -.2]]
    return [dict(active=i, left_team=np.array(positions), left_team_roles=[0, 1, 5, 7, 9],
                 ball=np.zeros(3), ball_owned_team=owner, game_mode=mode, sticky_actions=[0]*10)
            for i in order]


def test_labels_follow_players_and_end_on_recovery_or_restart():
    coach = AfterLoss()
    for owner in (1, 0, -1):
        assert coach.targets(frame(owner)) == [-1]*4
    # Closest outfielder presses left; cover player retreats diagonally left/up.
    assert coach.targets(frame(1)) == [1, 2, -1, -1]
    assert coach.targets(frame(1, order=(3, 2, 4, 1))) == [-1, 2, -1, 1]
    assert coach.targets(frame(-1)) == [-1]*4
    assert coach.targets(frame(1)) == [1, 2, -1, -1]
    assert coach.targets(frame(1, mode=3)) == [-1]*4
    assert coach.targets(frame(1)) == [-1]*4
    coach.targets(frame(0))
    assert coach.targets(frame(1))[0] == 1
    assert coach.targets(frame(0)) == [-1]*4


def test_cover_at_anchor_releases_sticky_motion():
    coach = AfterLoss()
    coach.targets(frame(0))
    raw = frame(1, [[-.99, 0], [.04, 0], [-.25, 0], [.5,.3], [.6,-.2]])
    assert coach.targets(raw) == [1, 0, -1, -1]
    raw[1]['sticky_actions'][4] = 1
    assert coach.targets(raw) == [1, 14, -1, -1]
