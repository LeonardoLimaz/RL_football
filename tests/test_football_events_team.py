"""Several controlled players: every player's command counts, one-player behaviour is unchanged."""
from core.football_events import FootballEventTracker


def state(active, team=0, player=1, ball=(.5, 0, .1), velocity=(0, 0, 0), score=(0, 0)):
    return dict(active=active, ball_owned_team=team, ball_owned_player=player,
                ball=list(ball), ball_direction=list(velocity), game_mode=0, score=list(score),
                left_team=[[-1, 0], [.5, 0], [.7, 0], [.3, .2]], right_team=[[1, 0], [.9, .3]])


def test_pass_by_a_non_first_controlled_player_is_attributed_to_that_player():
    tracker = FootballEventTracker()
    carrier = state(active=1)                     # observation of controlled player 0 (idle, owns the ball)
    watcher = state(active=3, player=1)           # another controlled player, far from the ball
    # player at index 1 owns the ball and asks for a pass; the first observation belongs to player index 3.
    flight = state(active=3, team=-1, player=-1, ball=(.53, 0, .1), velocity=(.03, 0, 0))
    events = tracker.transition(watcher, 0, flight, 0, extra_requests=[(carrier, 11)])
    assert [e['kind'] for e in events] == ['kick_candidate'] and events[0]['player'] == 1
    received = state(active=3, team=0, player=2, ball=(.7, 0, .1))
    events = tracker.transition(flight, 0, received, 1)
    assert events[0]['kind'] == 'pass_completed' and events[0]['player'] == 1 and events[0]['receiver'] == 2


def test_without_extra_requests_the_other_players_command_is_not_seen():
    tracker = FootballEventTracker()
    watcher = state(active=3, player=1)
    flight = state(active=3, team=-1, player=-1, ball=(.53, 0, .1), velocity=(.03, 0, 0))
    assert tracker.transition(watcher, 0, flight, 0) == []   # the old one-player call cannot attribute it


def world(active, team, player):
    """Same world for every controlled player; only ``active`` differs. Players 1 and 2 stand next to the ball."""
    s = state(active=active, team=team, player=player)
    s['left_team'] = [[-1, 0], [.5, 0], [.51, 0], [.3, .2]]
    return s


def test_owner_wins_over_a_nearby_player_but_a_free_ball_with_two_requests_is_ambiguous():
    flight = state(active=1, team=-1, player=-1, ball=(.55, 0, .1), velocity=(.03, 0, 0))
    # Ball owned by player 1: a command from player 2 does not make the contact ambiguous.
    tracker = FootballEventTracker()
    events = tracker.transition(world(1, 0, 1), 12, flight, 0, extra_requests=[(world(2, 0, 1), 12)])
    assert [e['kind'] for e in events] == ['kick_candidate'] and events[0]['player'] == 1
    # Free ball and two players commanding next to it: ambiguous, never a double credit.
    tracker = FootballEventTracker()
    events = tracker.transition(world(1, -1, -1), 12, flight, 0, extra_requests=[(world(2, -1, -1), 12)])
    assert [e['kind'] for e in events] == ['contact_ambiguous']
