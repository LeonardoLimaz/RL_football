"""Vídeos de comportamento para o relatório do E10: as mesmas situações jogadas por agentes diferentes.

    python -m scripts.make_e10_videos --out videos/e10 --exercise-seed e10_easy:9100001 ...
        --candidate e8=ckpt:...:argmax --candidate dagger=ckpt:...:argmax

* clipes de exercício: um episódio do motor por (candidato, cenário, seed), renderizado quadro a
  quadro, com legenda (agente, cenário, seed) e uma faixa vermelha "CHUTE" por 8 quadros depois de
  qualquer comando de chute;
* clipes de jogo (``--game-clip``): os primeiros ``--game-steps`` passos de uma partida completa
  contra um oponente (``builtin``, ``random`` ou uma pasta de submissão), renderizados por
  ``arena.match.play_match``.

Mesma receita de baixo nível dos renderizadores de diagnóstico anteriores
(``scripts/render_event_validation.py``, ``scripts/diagnose_e6_shots.py``: ``arena.match._make_engine``
com render ligado, gravador ``imageio`` e legenda com PIL), mas joga um agente ao vivo em vez de
reproduzir ações gravadas.

As seeds vêm do banco de avaliação (ver ``scripts/eval_e10_agents.py``), então cada clipe pode ser
ligado a um registro de avaliação em cache. A renderização usa GL por software (~10 passos/s).
``index.json`` lista cada clipe com o resultado e a contagem de comandos de chute.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def caption(frame, lines, shooting):
    from PIL import Image, ImageDraw
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.rectangle([4, 4 + 14 * i, 8 + 7 * len(line), 18 + 14 * i], fill=(0, 0, 0))
        draw.text((6, 5 + 14 * i), line, fill=(255, 255, 255))
    if shooting:
        draw.rectangle([image.width - 92, 4, image.width - 4, 24], fill=(200, 0, 0))
        draw.text((image.width - 80, 8), 'CHUTE', fill=(255, 255, 255))
    return np.asarray(image)


def exercise_clip(name, spec, scenario, seed, path):
    import imageio
    from arena.match import _make_engine
    from scripts.eval_e10_agents import make_agent
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures()
    agent = make_agent(spec, seed)
    env = _make_engine(4, 0, seed, scenario, True, None)
    writer = imageio.get_writer(str(path), fps=10, macro_block_size=1)
    shots, last_shot, step, best_x = 0, -99, 0, -1.0
    try:
        obs = env.reset(); agent.reset(); done = False
        while not done:
            actions = [int(a) for a in agent.act(obs)]
            owned_shot = any(a == 12 and o['ball_owned_team'] == 0 and o['ball_owned_player'] == o['active']
                             for o, a in zip(obs, actions))
            if owned_shot:
                shots += 1
                last_shot = step
            obs, _, done, _ = env.step(actions)
            step += 1
            best_x = max(best_x, float(obs[0]['ball'][0]))
            frame = np.asarray(env.render(mode='rgb_array'), dtype=np.uint8)
            writer.append_data(caption(frame, [f'{name}  |  {scenario}  |  seed {seed}', f'passo {step}'], step - last_shot <= 8))
        score = [int(v) for v in obs[0]['score']]
        for _ in range(10):  # segura o último quadro para o resultado ficar visível
            writer.append_data(caption(frame, [f'{name}  |  {scenario}  |  seed {seed}', f'fim: {score[0]}-{score[1]}'], False))
    finally:
        writer.close(); env.close(); agent.close()
    return dict(kind='exercise', candidate=name, scenario=scenario, seed=seed, file=path.name, steps=step,
                goals_for=score[0], goals_against=score[1], scored=int(score[0] > score[1]), shot_commands=shots, max_ball_x=round(best_x, 2))


def game_clip(name, spec, opponent, seed, steps, path):
    from arena.agents import BuiltinAI, make_agent as arena_agent
    from arena.match import play_match
    from scripts.eval_e10_agents import make_agent
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures()
    agent = make_agent(spec, seed)
    rival = BuiltinAI() if opponent == 'builtin' else arena_agent(opponent, seed=seed + 17)
    try:
        result = play_match(agent, rival, seed=seed, max_steps=steps, video_path=path)
    finally:
        rival.close(); agent.close()
    return dict(kind='game', candidate=name, opponent=opponent, seed=seed, file=path.name, steps=result.steps,
                goals_for=result.goals_left, goals_against=result.goals_right, shot_commands=int(agent.counters['owned_shot_commands']),
                advanced_possession_steps=int(agent.counters['advanced_owned_steps']))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate', action='append', required=True, metavar='NAME=SPEC')
    parser.add_argument('--exercise-seed', action='append', default=[], metavar='SCENARIO:SEED')
    parser.add_argument('--game-clip', action='append', default=[], metavar='OPPONENT:SEED')
    parser.add_argument('--game-steps', type=int, default=1000)
    parser.add_argument('--only', choices=['exercises', 'games'], default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.out / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    done = {e['file'] for e in index}
    candidates = dict(c.split('=', 1) for c in args.candidate)
    jobs = []
    if args.only != 'games':
        for item in args.exercise_seed:
            scenario, seed = item.split(':')
            jobs += [('exercise', n, s, scenario, int(seed)) for n, s in candidates.items()]
    if args.only != 'exercises':
        for item in args.game_clip:
            opponent, seed = item.rsplit(':', 1)
            jobs += [('game', n, s, opponent, int(seed)) for n, s in candidates.items()]
    for kind, name, spec, target, seed in jobs:
        file = f"{name}__{target.replace('/', '_')}__{seed}.mp4"
        if file in done and (args.out / file).exists():
            continue
        path = args.out / file
        print('gravando', file, flush=True)
        entry = exercise_clip(name, spec, target, seed, path) if kind == 'exercise' else game_clip(name, spec, target, seed, args.game_steps, path)
        index.append(entry)
        index_path.write_text(json.dumps(index, indent=2))
        print('  ', {k: v for k, v in entry.items() if k not in ('file', 'kind')}, flush=True)


if __name__ == '__main__':
    main()
