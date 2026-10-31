from copy import deepcopy
from core.football_events import FootballEventTracker


def state(active=1, team=0, player=1, ball=(.5,0,.1), velocity=(0,0,0), mode=0, score=(0,0)):
    return dict(active=active, ball_owned_team=team, ball_owned_player=player,
                ball=list(ball), ball_direction=list(velocity), game_mode=mode, score=list(score),
                left_team=[[-1,0],[.5,0],[.7,0]], right_team=[[1,0],[.9,.3]])


def test_request_alone_no_event_and_switch_does_not_transfer_sender():
    tracker = FootballEventTracker()
    s = state()
    assert tracker.transition(s,11,s,0) == []
    flight = state(active=2, team=-1,player=-1,ball=(.53,0,.1),velocity=(.03,0,0))
    events = tracker.transition(s,0,flight,1)
    assert events[0]['kind']=='kick_candidate' and events[0]['player']==1
    received = state(active=2,team=0,player=2,ball=(.7,0,.1))
    events = tracker.transition(flight,0,received,2)
    assert events[0]['kind']=='pass_completed'
    assert events[0]['player']==1 and events[0]['receiver']==2


def test_first_touch_is_supported_and_goal_reset_is_not_a_kick():
    tracker = FootballEventTracker()
    free = state(team=-1,player=-1)
    shot = state(team=-1,player=-1,ball=(.54,0,.1),velocity=(.04,0,0))
    e = tracker.transition(free,12,shot,0)
    assert e[0]['first_touch']
    goal = state(team=-1,player=-1,ball=(0,0,.1),score=(1,0))
    events = tracker.transition(shot,12,goal,1,True)
    assert {e['kind'] for e in events} == {'goal','goal_credit_candidate'}
    assert not tracker.flight and not tracker.pending


def test_interception_breaks_assist_chain_and_no_assist_for_same_player():
    t = FootballEventTracker()
    s=state()
    f=state(team=-1,player=-1,velocity=(.03,0,0))
    t.transition(s,11,f,0)
    recv=state(active=2,player=2,ball=(.7,0,.1))
    assert t.transition(f,0,recv,1)[0]['kind']=='pass_completed'
    assert t.last_pass
    rival=state(team=1,player=0)
    t.transition(recv,0,rival,2)
    assert t.last_pass is None
    goal=state(score=(1,0))
    assert not any(e['kind']=='assist_credit_candidate' for e in t.transition(rival,0,goal,3))


def test_direct_assist_candidate_and_contested_first_touch():
    t=FootballEventTracker()
    s=state()
    f=state(team=-1,player=-1,velocity=(.03,0,0))
    t.transition(s,11,f,0)
    recv=state(active=2,player=2,ball=(.7,0,.1))
    t.transition(f,0,recv,1)
    shot=state(active=2,team=-1,player=-1,ball=(.73,0,.1),velocity=(.04,0,0))
    t.transition(recv,12,shot,2)
    events=t.transition(shot,0,state(score=(1,0)),3)
    assert [e['player'] for e in events if e['kind']=='assist_credit_candidate']==[1]
    assert [e['player'] for e in events if e['kind']=='goal_credit_candidate']==[2]
    t.reset()
    contested=state(team=-1,player=-1)
    contested['right_team'][1]=[.5,.001]
    events=t.transition(contested,12,f,0)
    assert events[0]['ambiguous']
    assert not any(e['kind']=='goal_credit_candidate' for e in t.transition(f,0,state(score=(1,0)),1))


def test_mode_changes_and_expired_requests_cannot_create_credit():
    t=FootballEventTracker()
    s=state()
    t.transition(s,12,s,0)
    f=state(team=-1,player=-1,velocity=(.04,0,0))
    assert t.transition(s,0,f,13)==[]
    t.transition(s,12,f,14)
    events=t.transition(f,0,state(mode=4),15)
    assert events[0]['kind']=='flight_unresolved'
    assert not t.flight and not t.pending


def test_control_switch_without_pass_is_not_a_completed_pass():
    t=FootballEventTracker()
    s=state()
    switched=state(active=2)
    assert t.transition(s,0,switched,0)==[]
    # Even a receiver change without an associated request/contact is not credited.
    assert t.transition(switched,0,state(active=2,player=2),1)==[]


def test_repeated_commands_form_one_candidate_and_mixed_commands_are_ambiguous():
    t=FootballEventTracker()
    s=state()
    for step in range(3):
        assert t.transition(s,11,s,step)==[]
    f=state(team=-1,player=-1,ball=(.53,0,.1),velocity=(.03,0,0))
    e=t.transition(s,11,f,3)
    assert len(e)==1 and e[0]['request_steps']==[0,1,2,3]
    assert t.transition(f,11,f,4)==[]
    t.reset()
    t.transition(s,11,s,0)
    e=t.transition(s,12,f,1)
    assert e[0]['ambiguous']
    assert not any(e['kind']=='goal_credit_candidate' for e in t.transition(f,0,state(score=(1,0)),2))


def test_no_credit_for_far_command_or_goal_conceded():
    t=FootballEventTracker()
    s=state(team=-1,player=-1,ball=(-.5,0,.1))
    f=state(team=-1,player=-1,ball=(-.47,0,.1),velocity=(.03,0,0))
    assert t.transition(s,12,f,0)==[]
    own=state()
    shot=state(team=-1,player=-1,velocity=(.03,0,0))
    t.transition(own,12,shot,1)
    events=t.transition(shot,0,state(score=(0,1)),2)
    assert {e['kind'] for e in events}=={'goal','goal_unattributed'}
