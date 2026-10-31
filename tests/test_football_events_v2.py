import json
from pathlib import Path
import pytest
from core.football_events import analyze
from core.football_events_v2 import FootballEventTrackerV2,analyze_v2
from tests.test_football_events import state


def test_earlier_adjacent_request_is_carried_to_goal_without_new_contact():
    t=FootballEventTrackerV2()
    far=state(team=-1,player=-1,ball=(.56,0,.1))
    near=state()
    assert t.transition(far,12,near,0)==[]
    assert t.transition(near,12,near,1)==[]
    flight=state(team=-1,player=-1,velocity=(.04,0,0))
    events=t.transition(near,0,flight,2)
    assert events[0]['request_steps']==[0,1]
    goal=t.transition(flight,0,state(score=(1,0)),3,True)
    assert next(e for e in goal if e['kind']=='goal_credit_candidate')['request_steps']==[0,1]


@pytest.mark.parametrize('break_kind',['player','command','mode'])
def test_extension_cannot_cross_player_command_or_mode_boundary(break_kind):
    t=FootballEventTrackerV2(); far=state(team=-1,player=-1,ball=(.56,0,.1))
    if break_kind=='player': far['active']=2
    near=state(); after=state(mode=1) if break_kind=='mode' else near
    t.transition(far,11 if break_kind=='command' else 12,after,0)
    flight=state(team=-1,player=-1,velocity=(.04,0,0))
    events=t.transition(near,12,flight,1)
    assert events[0]['request_steps']==[1]


def test_remote_request_does_not_create_a_candidate_and_window_stays_bounded():
    t=FootballEventTrackerV2(); far=state(ball=(-.5,0,.1))
    t.transition(far,12,far,0)
    near=state(); flight=state(team=-1,player=-1,velocity=(.04,0,0))
    assert t.transition(near,0,flight,1)==[]
    t.reset()
    for step in range(30): t.transition(near,12,near,step)
    events=t.transition(near,12,flight,30)
    assert min(events[0]['request_steps'])>=18
    assert events[0]['ambiguous']
    assert not any(e['kind']=='goal_credit_candidate' for e in t.transition(flight,0,state(score=(1,0)),31,True))


def test_d5_regression_contact_stays_fixed_and_request_127_is_included():
    p=Path('results/d5_e6_shots/control_left_2026111300.jsonl')
    if not p.exists(): pytest.skip('Local D5 corpus unavailable')
    rows=[json.loads(s) for s in p.read_text().splitlines()][:136]
    old=next(e for e in analyze(rows) if e['kind']=='kick_candidate')
    new=next(e for e in analyze_v2(rows) if e['kind']=='kick_candidate')
    assert old['request_steps']==[128,129] and new['request_steps']==[127,128,129]
    assert old['step']==new['step']==135
