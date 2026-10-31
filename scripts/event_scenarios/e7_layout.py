"""Seeded approach exercises: one attacker and an active opposing keeper."""
import random
from gfootball.scenarios import Team,e_PlayerRole_GK,e_PlayerRole_CB


def build(builder,phase):
    # Installed GRF Scenario exposes its Config here; pin/test this API in image.
    cfg=builder._config
    rng=random.Random(int(cfg['game_engine_random_seed']) if 'game_engine_random_seed' in cfg else 0)
    x=(.72,.40,.02)[phase]+rng.uniform(-.04,.04)
    y=rng.uniform(-.25,.25)
    builder.config().game_duration=400
    builder.config().deterministic=False
    builder.config().offsides=False
    builder.config().end_episode_on_score=True
    builder.config().end_episode_on_out_of_play=True
    builder.config().end_episode_on_possession_change=True
    builder.SetBallPosition(x+.02,y)
    builder.SetTeam(Team.e_Left)
    builder.AddPlayer(-1.,0.,e_PlayerRole_GK,lazy=True,controllable=False)
    builder.AddPlayer(x,y,e_PlayerRole_CB)
    builder.SetTeam(Team.e_Right)
    # Right-team coordinates are mirrored: -1 places this keeper at the target goal.
    builder.AddPlayer(-1.,0.,e_PlayerRole_GK)
