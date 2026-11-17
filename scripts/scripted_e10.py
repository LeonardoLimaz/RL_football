"""Agente de regras v2 do E10: além de correr e chutar, passa sob pressão, desvia de defensores e apoia.

O v1 (``Scripted`` em ``eval_e10_agents``) só corre ao gol e chuta; nunca passa, então a imitação dele
não ensina passe. Este v2 é uma função pura das observações brutas (sem estado), então pode rotular
qualquer estado (DAgger) e é fácil de testar. Regras, em ordem:

1. com a bola, x >= SHOOT_X: chuta (ação 12);
2. com a bola e um defensor a menos de PRESSURE: passa (9 curto, 11 longo) para o companheiro mais
   adiantado que esteja à frente (>= MIN_GAIN em x), livre (nenhum rival a menos de OPEN dele) e com
   linha de passe limpa (nenhum rival a menos de LANE do segmento); sem esse companheiro, segue conduzindo;
3. com a bola: corre escolhendo, entre 8 direções, a que mais avança ao gol e mais se afasta dos rivais;
4. sem a bola, com um companheiro conduzindo: vai apoiar, à frente e ao lado dele;
5. caso contrário: vai à bola.

Ações do GRF: 0 parado, 1..8 direções (esquerda, e sentido horário), 9 passe curto, 10 passe alto,
11 passe longo, 12 chute.
"""
import numpy as np

SHOOT_X = 0.70
PRESSURE = 0.10
OPEN = 0.10
LANE = 0.05
MIN_GAIN = 0.05
SHORT_PASS_RANGE = 0.30
STEP = 0.03
DODGE_RANGE, DODGE_WEIGHT = 0.08, 2.0   # penaliza chegar a menos de DODGE_RANGE de um rival
SUPPORT_AHEAD, SUPPORT_SIDE = 0.12, 0.15
SUPPORT_MAX_X = 0.85

DIRECTIONS = np.array([[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]], float)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]
GOAL = np.array([1.0, 0.0])


def direction(delta):
    """Ação 1..8 cuja direção melhor corresponde a ``delta``."""
    return int((DIRECTIONS @ np.asarray(delta, float)).argmax()) + 1


def _rivals(obs):
    roles = np.asarray(obs['right_team_roles'])
    positions = np.asarray(obs['right_team'], float)
    return positions[roles != 0]          # sem o goleiro rival


def _mates(obs, me_index):
    roles = np.asarray(obs['left_team_roles'])
    positions = np.asarray(obs['left_team'], float)
    return [(i, positions[i]) for i in range(len(positions)) if i != me_index and roles[i] != 0]


def _distance_to_segment(point, a, b):
    ab = b - a
    t = 0.0 if not ab.any() else float(np.clip(((point - a) @ ab) / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


def _pass_target(me, mates, rivals):
    best = None
    for _, mate in mates:
        if mate[0] - me[0] < MIN_GAIN:
            continue
        if len(rivals) and np.linalg.norm(rivals - mate, axis=1).min() < OPEN:
            continue
        if len(rivals) and min(_distance_to_segment(r, me, mate) for r in rivals) < LANE:
            continue
        if best is None or mate[0] > best[0]:
            best = mate
    return best


def _carry_direction(me, rivals):
    to_goal = (GOAL - me) / max(float(np.linalg.norm(GOAL - me)), 1e-6)
    best, best_score = 0, -1e9
    for k, d in enumerate(DIRECTIONS):
        point = me + STEP * d
        clearance = min(float(np.linalg.norm(rivals - point, axis=1).min()), 0.15) if len(rivals) else 0.15
        close = max(0.0, DODGE_RANGE - clearance) / DODGE_RANGE      # 0 (longe) .. 1 (em cima do rival)
        score = float(d @ to_goal) + 2.0 * clearance - DODGE_WEIGHT * close - (1.0 if abs(point[1]) > 0.40 else 0.0)
        if score > best_score:
            best, best_score = k, score
    return best + 1


def decide_one(obs):
    me_index = int(obs['active'])
    me = np.asarray(obs['left_team'][me_index], float)
    ball = np.asarray(obs['ball'][:2], float)
    owner_team, owner_player = int(obs['ball_owned_team']), int(obs['ball_owned_player'])
    if owner_team == 0 and owner_player == me_index:
        if ball[0] >= SHOOT_X:
            return 12
        rivals = _rivals(obs)
        if len(rivals) and np.linalg.norm(rivals - me, axis=1).min() < PRESSURE:
            target = _pass_target(me, _mates(obs, me_index), rivals)
            if target is not None:
                return 9 if np.linalg.norm(target - me) <= SHORT_PASS_RANGE else 11
        return _carry_direction(me, rivals)
    if owner_team == 0:                    # um companheiro conduz: apoia à frente e ao lado
        carrier = np.asarray(obs['left_team'][owner_player], float)
        side = SUPPORT_SIDE if me_index % 2 == 0 else -SUPPORT_SIDE
        target = np.array([min(carrier[0] + SUPPORT_AHEAD, SUPPORT_MAX_X), float(np.clip(carrier[1] + side, -0.40, 0.40))])
        return direction(target - me)
    return direction(ball - me)


def decide_v2(observations):
    return [decide_one(o) for o in observations]
