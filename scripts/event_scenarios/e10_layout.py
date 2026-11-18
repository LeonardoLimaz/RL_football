"""Exercícios do currículo E10 na interface 5v5: 4 atacantes controlados + goleiro.

Mesmo formato de time do ``5_vs_5`` (goleiros não controláveis, quatro jogadores de
linha por lado), de modo que o codificador DB5, as máscaras e a política não mudam.
A recompensa continua ``scoring``; nada aqui premia comandos. As coordenadas do
time da direita são espelhadas pelo motor: no referencial da direita, (-x, -y)
corresponde ao mundo (x, y).
"""
import random
from gfootball.scenarios import (Team, e_PlayerRole_GK, e_PlayerRole_RM, e_PlayerRole_CF,
                                 e_PlayerRole_LB, e_PlayerRole_CB)

# fase -> (x_da_bola, duração, defensores_parados)
PHASES = {
    0: (.70, 300, True),  # finish: só o goleiro defende
    1: (.35, 400, False),  # approach: quatro defensores ativos
    2: (.15, 500, False),  # passe sob pressão: marcadores perto de quem conduz a bola
    3: (.82, 200, True),  # finalização fácil: corrida menor, faixa central, só o goleiro defende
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
        # Parados atrás da jogada: finalização sem pressão, só contra o goleiro.
        for dy, role in ((-.3, e_PlayerRole_RM), (-.1, e_PlayerRole_CF), (.1, e_PlayerRole_LB), (.3, e_PlayerRole_CB)):
            builder.AddPlayer(.5, dy, role, lazy=True)
    else:
        # Defensores dados em coordenadas do MUNDO (lado da bola = ball_x), depois espelhados.
        if phase == 1:  # approach: linha defensiva à frente da bola
            world = ((x + .25, y), (x + .30, -y), (x + .40, 0.), (x + .20, y * .5))
        else:  # passe sob pressão: dois marcadores em cima de quem conduz a bola
            world = ((x + .08, y + .03), (x + .05, y - .12), (x + .20, 0.), (x + .30, -y))
        roles = (e_PlayerRole_CB, e_PlayerRole_LB, e_PlayerRole_RM, e_PlayerRole_CF)
        for (wx, wy), role in zip(world, roles):
            wx, wy = min(.9, wx), max(-.4, min(.4, wy))
            builder.AddPlayer(-wx, -wy, role)
