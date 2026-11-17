"""Coletor do E10: o worker do E9 sem shaping, com exercícios do currículo misturados ao 5v5.

A avaliação reutiliza, sem alteração, os contadores da arena do E9 (``evaluate_match``),
então os dois braços são pontuados pelo mesmo código. A recompensa é só ``5 * scoring``.
"""
import traceback

import numpy as np
import torch

from core.curriculum import FULL_GAME, next_is_exercise
from core.db5_encoder import encode_raw
from scripts.db5_attack_runtime import evaluate_match  # noqa: F401  (reexportado)


JITTER = 0.0  # o jitter na cota enviesa a fração de longo prazo (simulação: 0,15 -> 36% em vez de 50%); só o stagger já reduz pela metade a oscilação


def worker(connection, seed, saved=None, full_fraction=1.0, stagger=0):
    """Um motor por cenário por processo. Partidas parciais recomeçam ao retomar.

        ``stagger`` é uma vantagem inicial determinística (em passos do motor, como crédito
        de jogo completo) que coloca os coletores em pontos diferentes do ciclo
        exercício/jogo completo.

    """
    torch.set_num_threads(1)
    from envs.custom_envs.gfootball import GFootballEnv
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures()
    rng = np.random.default_rng(seed)
    episodes = 0
    full_steps, exercise_steps = (stagger if full_fraction < 1.0 else 0), 0
    if saved:
        rng.bit_generator.state = saved['rng']
        episodes = saved['episodes']
        full_steps, exercise_steps = saved['full_steps'], saved['exercise_steps']
    envs = {}
    pool = None
    phase_scenario = None
    scenario = FULL_GAME
    current = None
    counters = None
    try:
        def reset():
            nonlocal episodes, current, counters, scenario
            # full_fraction == 0.0 significa só exercício (braço de diagnóstico, sem jogos completos).
            exercise = (phase_scenario is not None and full_fraction == 0.0) or (
                        full_fraction < 1.0 and phase_scenario is not None
                        and next_is_exercise(full_steps, exercise_steps, full_fraction,
                                             (float(rng.uniform(-JITTER, JITTER)) if JITTER else 0.0)))
            scenario = phase_scenario if exercise else FULL_GAME
            if scenario == FULL_GAME:
                choices, probabilities = zip(*pool)
                current = str(rng.choice(choices, p=probabilities))
            else:
                current = 'builtin'  # os exercícios são jogados contra a IA do motor
            if scenario not in envs:
                envs[scenario] = GFootballEnv(scenario, rewards='scoring', controlled_players=4, opponent=current)
            else:
                envs[scenario].set_opponent(current)
            envs[scenario].reset(seed=int(rng.integers(2**31 - 1)))
            episodes += 1
            counters = dict(steps=0, own_possession=0, advanced_possession=0,
                            owned_pass_requests=0, owned_shot_requests=0, owned_left=0,
                            possession_gains=0, possession_losses=0)
            return encode_raw(envs[scenario].raw_observations())
        while True:
            command, payload = connection.recv()
            if command == 'init':
                pool, phase_scenario = payload
                connection.send(reset())
            elif command == 'pool':
                pool = payload
                connection.send(True)
            elif command == 'phase':
                phase_scenario = payload  # vale a partir do próximo fim de episódio
                connection.send(True)
            elif command == 'state':
                connection.send(dict(rng=rng.bit_generator.state, episodes=episodes,
                                     full_steps=full_steps, exercise_steps=exercise_steps,
                                     abandoned_partial_steps=counters['steps']))
            elif command == 'step':
                env = envs[scenario]
                raw = env.raw_observations()
                counters['steps'] += 1
                if scenario == FULL_GAME:
                    full_steps += 1
                else:
                    exercise_steps += 1
                for obs, action in zip(raw, payload):
                    owned = obs['ball_owned_team'] == 0 and obs['ball_owned_player'] == obs['active']
                    if owned:
                        counters['own_possession'] += 1
                        counters['advanced_possession'] += int(obs['ball'][0] >= 0.6 and abs(obs['ball'][1]) <= 0.27)
                        counters['owned_pass_requests'] += int(action in (9, 10, 11))
                        counters['owned_shot_requests'] += int(action == 12)
                        counters['owned_left'] += int(action == 1)
                _, reward, terminated, truncated, _ = env.step(payload)
                done = terminated or truncated
                after = env.raw_observations()[0]
                counters['possession_gains'] += int(raw[0]['ball_owned_team'] != 0 and after['ball_owned_team'] == 0)
                counters['possession_losses'] += int(raw[0]['ball_owned_team'] == 0 and after['ball_owned_team'] != 0)
                record = None
                if done:
                    score = [int(v) for v in after['score']]
                    record = dict(counters, score=score, opponent=current, episode=episodes, scenario=scenario)
                    features = reset()
                else:
                    features = encode_raw(env.raw_observations())
                connection.send((features, reward * 5.0, done, record))
            elif command == 'close':
                break
            else:
                raise ValueError(command)
    except BaseException:
        connection.send({'error': traceback.format_exc()})
    finally:
        for env in envs.values():
            env.close()
        connection.close()
