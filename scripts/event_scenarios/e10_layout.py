"""E10 curriculum exercises in the 5v5 interface: 4 controlled attackers + keeper.

Same team shape as ``5_vs_5`` (uncontrollable keepers, four outfield players per
side) so the DB5 encoder, masks and policy are unchanged.  Rewards stay
``scoring``; nothing here rewards commands.  Right-team coordinates are
mirrored by the engine: right-frame (-x, -y) is world (x, y).
"""
import random
from gfootball.scenarios import (Team, e_PlayerRole_GK, e_PlayerRole_RM, e_PlayerRole_CF,
                                 e_PlayerRole_LB, e_PlayerRole_CB)

# phase -> (ball_x, duration, defenders_lazy)
PHASES = {
    0: (.70, 300, True),    # finish: only the keeper defends
    1: (.35, 400, False),   # approach: four active defenders
    2: (.15, 500, False),   # pass under pressure: markers close to the carrier
    3: (.82, 200, True),    # easy finish: shorter run-up, central lane, only the keeper defends
}


def build(builder, phase):
    cfg = builder._config
    rng = random.Random(int(cfg['game_engine_random_seed']) if 'game_engine_random_seed' in cfg else 0)
    ball_x, duration, lazy = PHASES[phase]
    x = ball_x + rng.uniform(-.04, .04)
    y = rng.uniform(-.15, .15) if phase == 3 else rng.uniform(-.25, .25)
    c = builder.config()
    c.game_duration = duration
    c.right_team_difficulty = .05
    c.left_team_difficulty = .05
    c.deterministic = False
    c.offsides = False
    c.end_episode_on_score = True
    c.end_episode_on_out_of_play = True
    c.end_episode_on_possession_change = True
    builder.SetBallPosition(x + .02, y)
    builder.SetTeam(Team.e_Left)
    builder.AddPlayer(-1., 0., e_PlayerRole_GK, controllable=False)
    builder.AddPlayer(x, y, e_PlayerRole_CF)
    builder.AddPlayer(x - .12, max(-.4, min(.4, y + .2)), e_PlayerRole_RM)
    builder.AddPlayer(x - .12, max(-.4, min(.4, y - .2)), e_PlayerRole_LB)
    builder.AddPlayer(x - .25, 0., e_PlayerRole_CB)
    builder.SetTeam(Team.e_Right)
    builder.AddPlayer(-1., 0., e_PlayerRole_GK, controllable=False)
    if lazy:
        # Parked behind the play: pressure-free finishing against the keeper only.
        for dy, role in ((-.3, e_PlayerRole_RM), (-.1, e_PlayerRole_CF), (.1, e_PlayerRole_LB), (.3, e_PlayerRole_CB)):
            builder.AddPlayer(.5, dy, role, lazy=True)
    else:
        # Defenders given in WORLD coordinates (ball side = ball_x), then mirrored.
        if phase == 1:   # approach: a defensive line ahead of the ball
            world = ((x + .25, y), (x + .30, -y), (x + .40, 0.), (x + .20, y * .5))
        else:            # pass under pressure: two markers on the carrier
            world = ((x + .08, y + .03), (x + .05, y - .12), (x + .20, 0.), (x + .30, -y))
        roles = (e_PlayerRole_CB, e_PlayerRole_LB, e_PlayerRole_RM, e_PlayerRole_CF)
        for (wx, wy), role in zip(world, roles):
            wx, wy = min(.9, wx), max(-.4, min(.4, wy))
            builder.AddPlayer(-wx, -wy, role)
