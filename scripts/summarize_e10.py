"""Tabelas do relatório do E10, a partir das saídas de eval_e10_agents e do painel da Frente C."""
import argparse
import json
from pathlib import Path

ORDER = ['scripted', 'e8_argmax', 'e8_sample', 'control_argmax', 'control_sample', 'curriculo_v1_argmax',
         'curriculo_v1_sample', 'curriculo_v2_argmax', 'curriculo_v2_sample', 'finish_only_argmax', 'finish_only_sample']
PANEL = [('e8_init', 'E8 inicial'), ('control', 'Controle'), ('curriculum', 'Currículo v1'),
         ('curriculum_v2', 'Currículo v2'), ('finish_only', 'Só finish')]
OPP = [('builtin', 'builtin'), ('random', 'random'), ('r1', 'liga r1'), ('r2', 'liga r2'), ('template', 'regras')]


def exercises(summary):
    lines = ['| Candidato | finish | approach | pass | ação mais usada |', '|---|---:|---:|---:|---|']
    for name in ORDER:
        s = summary.get(name)
        if not s:
            continue
        cell = lambda k: f"{s[k]['scored']}/{s[k]['episodes']} = {s[k]['rate']:.2f}" if k in s else '-'
        top = next(iter(s['top_actions'].items()), ('-', 0))
        lines.append(f"| {name} | {cell('e10_finish')} | {cell('e10_approach')} | {cell('e10_pass')} | {top[0]} ({top[1]:.0%}) |")
    return lines


def games(summary):
    lines = ['| Candidato | V-E-D | gols | score | posse avançada | oport. chute | cmd chute |', '|---|---|---|---:|---:|---:|---:|']
    for name in ORDER:
        s = summary.get(name, {}).get('game_vs_builtin')
        if s:
            c = s['counters']
            lines.append(f"| {name} | {s['wins']}-{s['draws']}-{s['losses']} | {s['goals_for']}-{s['goals_against']} | {s['score']:.3f} | "
                         f"{c.get('advanced_owned_steps', 0)} | {c.get('shot_opportunities', 0)} | {c.get('owned_shot_commands', 0)} |")
    return lines


def panel(root):
    head = '| Candidato | ' + ' | '.join(label for _, label in OPP) + ' |'
    lines = [head, '|---|' + '---:|' * len(OPP)]
    for key, label in PANEL:
        path = root / key / 'summary.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        row = []
        for opp, _ in OPP:
            match = next((v for k, v in data.items() if k.split('/')[-1] == opp), None)
            row.append(f"{match['score']:.2f} ({match['goals_for']}-{match['goals_against']})" if match else '-')
        lines.append(f'| {label} | ' + ' | '.join(row) + ' |')
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval', type=Path, default=Path('results/e10/eval_baselines/summary.json'))
    parser.add_argument('--panel', type=Path, default=Path('results/e10_panel'))
    args = parser.parse_args()
    summary = json.loads(args.eval.read_text())['summary']
    print('## Exercícios (40 episódios cada, sementes disjuntas do treino)\n'); print('\n'.join(exercises(summary)))
    print('\n## Partidas completas contra o builtin (12 seeds x 2 lados = 24 jogos)\n'); print('\n'.join(games(summary)))
    print('\n## Painel da Frente C: score (gols pró-contra), 24 jogos por adversário, argmax\n'); print('\n'.join(panel(args.panel)))


if __name__ == '__main__':
    main()
