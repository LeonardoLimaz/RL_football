import numpy as np
import pytest
from core.football_credit import episode_credit
from scripts.train_episode_credit import episode_targets


def example():
    rewards=[0.,0.,0.,0.,1.]
    actions=[11,11,12,12,0]
    players=[2,2,1,1,1]
    events=[dict(id=7,kind='goal',step=4,delta=[1,0]),
            dict(kind='goal_credit_candidate',goal_event=7,player=1,kick_step=3,request_steps=[2,3]),
            dict(kind='assist_credit_candidate',goal_event=7,player=2,kick_step=1,request_steps=[0,1])]
    return rewards,actions,players,events


def test_credit_is_bounded_and_goes_to_requests_not_goal_frame():
    inputs=example()
    r,stats=episode_credit(*inputs,True)
    np.testing.assert_allclose(r,[.1,.1,.1,.1,1.])
    assert stats['applied_bonus']==pytest.approx(.4)
    assert inputs[0]==[0,0,0,0,1]
    unchanged,shadow=episode_credit(*inputs,False)
    np.testing.assert_equal(unchanged,inputs[0])
    assert shadow['applied_bonus']==0 and shadow['shadow_bonus']==pytest.approx(.4)


def test_duplicate_goals_and_wrong_episode_or_player_fail_closed():
    rewards,actions,players,events=example()
    with pytest.raises(ValueError):
        episode_credit(rewards,actions,players,events+[events[-1]],True)
    with pytest.raises(ValueError):
        episode_credit(rewards,actions,[9]*5,events,True)
    with pytest.raises(ValueError):
        episode_credit(rewards,actions,players,events[1:],True)
    events[1]['request_steps']=[6]
    with pytest.raises(ValueError):
        episode_credit(rewards,actions,players,events,True)


def test_plain_passes_and_goals_without_linked_requests_have_no_bonus():
    r,a,p,e=example()
    result,stats=episode_credit(r,a,p,[e[0],dict(kind='pass_completed')],True)
    np.testing.assert_equal(result,r)
    assert stats['applied_bonus']==0


def test_gae_is_recomputed_after_credit_and_never_crosses_episode_boundary():
    r,a,p,e=example()
    episode=dict(rewards=r,actions=a,players=p,events=e,values=np.zeros(5,np.float32),timeout=False,terminal_value=0)
    _,control,_=episode_targets(episode,False,1.,1.)
    _,credit,_=episode_targets(episode,True,1.,1.)
    np.testing.assert_allclose(control,[1]*5)
    np.testing.assert_allclose(credit,[1.4,1.3,1.2,1.1,1.],rtol=1e-6)
    zero=dict(rewards=[0.],actions=[0],players=[1],events=[],values=np.zeros(1,np.float32),timeout=False,terminal_value=900)
    _,returns,_=episode_targets(zero,True)
    assert returns[0]==0
    zero['timeout']=True
    _,returns,_=episode_targets(zero,True,.9,1.)
    assert returns[0]==pytest.approx(810.)


def test_real_d4_assist_fixture_has_expected_bounded_credit():
    import json
    from pathlib import Path
    path=Path('results/d4_event_validation/assist_fixtures/assist_empty_left_17.jsonl')
    if not path.exists():
        pytest.skip('Local diagnostic corpus not available')
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    from core.football_events import analyze
    reward=[float(row['after']['score'][0]-row['before']['score'][0]) for row in rows]
    adjusted,stats=episode_credit(reward,[r['action'] for r in rows],[r['before']['active'] for r in rows],analyze(rows),True)
    assert stats['goal_credits']==stats['assist_credits']==1
    assert adjusted.sum()==pytest.approx(1.4)
    assert adjusted[-1]==1
    np.testing.assert_allclose(adjusted[[6,8]],[.1,.1])
