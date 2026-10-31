import numpy as np
import pytest
from core.football_features import additional_features


def raw():
    return dict(active=1, left_team=np.array([[-1.,0.],[.5,.1],[.7,.1]]),
                right_team=np.array([[1.,0.],[.6,.1]]), right_team_active=[1,1],
                left_team_active=[1,1,1], ball=[.5,.1,0.], sticky_actions=[0]*10,
                ball_owned_team=0, ball_owned_player=1, steps_left=1500,score=[2,1],
                left_team_tired_factor=[0.,.3,0.])


def test_features_encode_observed_geometry_and_possession():
    features = additional_features(raw())
    assert features.shape == (24,)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features[10:17],[1.,0.,.5,.2,.3,0.,0.])
    np.testing.assert_allclose(features[20:24],[.05,0.,.05,.1], atol=1e-6)


def test_inactive_players_do_not_define_pressure_and_no_teammates_is_finite():
    obs = raw()
    obs['right_team_active'] = [0,0]
    obs['left_team_active'] = [0,1,0]
    features = additional_features(obs)
    np.testing.assert_allclose(features[20:24],[0.,0.,1.,1.])
    assert np.isfinite(features).all()


def test_free_ball_and_clipped_match_context():
    obs = raw()
    obs.update(ball_owned_team=-1,ball_owned_player=-1,steps_left=5000,score=[0,20])
    np.testing.assert_equal(additional_features(obs)[10:14],[0.,1.,1.,-1.])
