"""Mede aproximação, finalização e passe com o detector de eventos validado (D4), com 4 jogadores controlados.

    python -m scripts.measure_events_e10 --out results/e10/events --games 12 --workers 5 \
        --candidate e8=ckpt:runs/e10/control_seed97/milestones/checkpoint_gs0.pt:argmax --candidate roteirizado=scripted

Joga jogos 5v5 completos contra a IA builtin, nos dois lados, com as mesmas seeds de ``eval_e10_agents``.
Em cada passo, o detector recebe a observação do primeiro jogador controlado e, em ``extra_requests``,
os pedidos dos outros três (ver ``core/football_events_team.py``; o V1 de ``core/football_events.py`` fica intacto). Definições fixadas ANTES de medir:

* **comandos**: passos em que o dono da bola pediu passe (9, 10, 11) ou chute (12);
* **contatos**: ``kick_candidate`` do detector (o pedido virou toque na bola), por tipo;
* **resultado**: ``pass_completed`` (recepção por companheiro), ``goal_credit_candidate`` (gol com chute rastreado);
* **passe com vantagem**: passe completo em que a bola avançou pelo menos 0,10 em x entre o chute e a recepção;
* **aproximação**: entradas, com a posse, na zona avançada (x >= 0,64 e |y| <= 0,27) e passos com posse nela.

Os eventos são candidatos heurísticos (o motor não dá um registro oficial de contatos), como no D4.
Cada jogo fica em cache, então uma execução interrompida retoma de onde parou.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path

GAME_SEED = 9_200_000          # mesmo banco de eval_e10_agents
ADVANTAGE = 0.10
ZONE_X, ZONE_Y = 0.64, 0.27


def play(task):
    name, spec, seed, side = task
    from arena.match import _make_engine
    from core.football_events_team import FootballEventTrackerTeam
    from scripts.eval_e10_agents import make_agent
    from scripts.validate_event_counterfactuals import register_fixtures
    register_fixtures()
    agent = make_agent(spec, seed)
    env = _make_engine(4 if side == 'left' else 0, 4 if side == 'right' else 0, seed, '5_vs_5', False, None)
    tracker = FootballEventTrackerTeam()
    counts = Counter()
    in_zone = False
    try:
        obs = env.reset(); agent.reset(); done = False; step = 0
        while not done:
            actions = [int(a) for a in agent.act(obs)]
            after, _, done, _ = env.step(actions)
            events = tracker.transition(obs[0], actions[0], after[0], step, done,
                                        extra_requests=list(zip(obs[1:], actions[1:])))
            for e in events:
                kind = e['kind']
                counts[kind] += 1
                if kind == 'kick_candidate':
                    counts['contact_' + e['kick_kind']] += 1
                elif kind == 'pass_completed':
                    if float(after[0]['ball'][0]) - float(e['origin'][0]) >= ADVANTAGE:
                        counts['pass_completed_advantage'] += 1
            owned = after[0]['ball_owned_team'] == 0
            zone = owned and float(after[0]['ball'][0]) >= ZONE_X and abs(float(after[0]['ball'][1])) <= ZONE_Y
            counts['zone_steps'] += int(zone)
            counts['zone_entries'] += int(zone and not in_zone)
            in_zone = zone
            obs = after; step += 1
        score = [int(v) for v in obs[0]['score']]
    finally:
        env.close(); agent.close()
    gf, ga = score
    return dict(name=name, seed=seed, side=side, steps=step, goals_for=gf, goals_against=ga,
                commands=dict(shot=int(agent.counters['owned_shot_commands']),
                              pass_=int(agent.counters['owned_pass_commands'])),
                events=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--candidate', action='append', required=True, metavar='NOME=ESPECIFICAÇÃO')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--games', type=int, default=12, help='seeds por lado (cada seed joga dos dois lados)')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    candidates = dict(c.split('=', 1) for c in args.candidate)
    args.out.mkdir(parents=True, exist_ok=True)
    records, pending = {n: [] for n in candidates}, []
    for name, spec in candidates.items():
        for i in range(args.games):
            for side in ('left', 'right'):
                cache = args.out / name / f'{GAME_SEED + i}_{side}.json'
                if cache.exists():
                    records[name].append(json.loads(cache.read_text()))
                else:
                    pending.append((name, (name, spec, GAME_SEED + i, side), cache))
    print(f'{sum(len(v) for v in records.values()) + len(pending)} jogos, {len(pending)} pendentes', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        futures = {pool.submit(play, task): (name, cache) for name, task, cache in pending}
        for n, future in enumerate(as_completed(futures), 1):
            name, cache = futures[future]
            record = future.result()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(record))
            records[name].append(record)
            if n % 10 == 0:
                print(f'  {n}/{len(pending)}', flush=True)
    summary = {}
    for name, rows in records.items():
        total = Counter()
        for r in rows:
            total.update(r['events']); total.update({'cmd_' + k: v for k, v in r['commands'].items()})
        games = len(rows)
        summary[name] = dict(games=games, goals_for=sum(r['goals_for'] for r in rows), goals_against=sum(r['goals_against'] for r in rows),
                             per_game={k: round(v / games, 2) for k, v in sorted(total.items())})
    (args.out / 'summary.json').write_text(json.dumps(dict(candidates=candidates, definitions=dict(advantage_x=ADVANTAGE, zone=[ZONE_X, ZONE_Y]),
                                                           summary=summary), indent=2))
    keys = ['cmd_shot', 'contact_shot', 'goal_credit_candidate', 'cmd_pass_', 'contact_pass', 'pass_completed', 'pass_completed_advantage', 'zone_entries', 'zone_steps']
    print(f"\n{'candidato':20s} " + ' '.join(f'{k[:13]:>13s}' for k in keys) + '   (médias por jogo)')
    for name, s in summary.items():
        print(f"{name:20s} " + ' '.join(f"{s['per_game'].get(k, 0):13.2f}" for k in keys))


if __name__ == '__main__':
    main()
