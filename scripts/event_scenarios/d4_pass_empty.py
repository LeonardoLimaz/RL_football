"""Artificial validation fixture: two attackers, empty goal, no defender.

Only for validating pass -> reception -> shot -> goal attribution.
Never used as a performance benchmark or added to training by this task.
"""
from gfootball.scenarios import Team, e_PlayerRole_GK, e_PlayerRole_CB


def build_scenario(builder):
    builder.config().game_duration = 200
    builder.config().deterministic = False
    builder.config().offsides = False
    builder.config().end_episode_on_score = True
    builder.config().end_episode_on_out_of_play = True
    builder.config().end_episode_on_possession_change = True
    builder.SetBallPosition(.7, -.28)
    builder.SetTeam(Team.e_Left)
    builder.AddPlayer(-1., 0., e_PlayerRole_GK)
    builder.AddPlayer(.7, 0., e_PlayerRole_CB)
    builder.AddPlayer(.7, -.3, e_PlayerRole_CB)
    builder.SetTeam(Team.e_Right)
    # Right-team coordinates are mirrored by the engine; this keeper stays far away.
    builder.AddPlayer(1., 0., e_PlayerRole_GK, lazy=True)
