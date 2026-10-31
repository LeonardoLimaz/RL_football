"""Summarize completed arena matches and training metrics without mixing samples."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ACTIONS = ['idle', 'left', 'top_left', 'top', 'top_right', 'right',
           'bottom_right', 'bottom', 'bottom_left', 'long_pass', 'high_pass',
           'short_pass', 'shot', 'sprint', 'release_direction', 'release_sprint',
           'sliding', 'dribble', 'release_dribble']


def wilson(wins, n):
    z = 1.959963984540054
    p = wins / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return max(0, center-half), min(1, center+half)


def read_lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--team', required=True)
    args = parser.parse_args()
    matches = read_lines(args.results / 'tournament/matches.jsonl')
    metrics = read_lines(args.run / 'metrics.jsonl')
    output = args.results / 'analysis'
    output.mkdir(exist_ok=True)
    rows, action_rows = [], []
    for opponent in ('[random]', '[builtin]'):
        selected = [m for m in matches if {m['left'], m['right']} == {args.team, opponent}]
        assert len(selected) == 20, f'Expected 20 completed matches vs {opponent}'
        assert all(not m['forfeit'] for m in selected), 'Report forfeits explicitly before summarizing'
        assert all(m['steps'] == 3001 for m in selected), 'Incomplete match'
        assert sum(m['left'] == args.team for m in selected) == 10
        goals = [(m['goals_left'], m['goals_right']) if m['left'] == args.team
                 else (m['goals_right'], m['goals_left']) for m in selected]
        w, d, l = [sum(int(sign(a, b)) for a, b in goals)
                   for sign in (lambda a,b: a>b, lambda a,b: a==b, lambda a,b: a<b)]
        low, high = wilson(w, len(goals))
        rows.append(dict(opponent=opponent, matches=len(goals), wins=w, draws=d,
                         losses=l, goals_for=sum(a for a,b in goals),
                         goals_against=sum(b for a,b in goals),
                         win_rate=w/len(goals), win_rate_ci95_low=low,
                         win_rate_ci95_high=high))
        counts = Counter()
        for match in selected:
            counts.update(match['action_counts'][args.team])
        for i, label in enumerate(ACTIONS):
            action_rows.append(dict(opponent=opponent, action=i, name=label,
                                    count=counts[str(i)], fraction=counts[str(i)]/sum(counts.values())))
    for name, data in [('summary.csv', rows), ('actions.csv', action_rows)]:
        with (output/name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    labels = ['random', 'builtin']
    left = np.zeros(2)
    for field, label, color in [('wins','Vitórias','#238b45'), ('draws','Empates','#a1a1a1'), ('losses','Derrotas','#cb181d')]:
        values = [r[field] for r in rows]
        axes[0].barh(labels, values, left=left, label=label, color=color)
        for i, value in enumerate(values):
            if value:
                axes[0].text(left[i]+value/2, i, str(value), ha='center', va='center', color='white')
        left += values
    axes[0].set(xlim=(0,20), xlabel='Partidas completas (10 por lado)', title='E0 final · resultados')
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5,-.18), ncol=3, fontsize=9)
    x = np.arange(2)
    axes[1].bar(x-.18,[r['goals_for']/20 for r in rows],.36,label='Marcados',color='#238b45')
    axes[1].bar(x+.18,[r['goals_against']/20 for r in rows],.36,label='Sofridos',color='#cb181d')
    axes[1].set(xticks=x, xticklabels=labels, ylabel='Gols por partida', title='E0 final · gols')
    axes[1].legend()
    fig.savefig(output/'results.png',dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
    for ax, opponent in zip(axes, ('[random]','[builtin]')):
        data=[a for a in action_rows if a['opponent']==opponent]
        ax.bar(range(19),[100*a['fraction'] for a in data],color='#2166ac')
        ax.set(xticks=range(19),xticklabels=ACTIONS,ylabel='% das ações',title=f'E0 final vs {opponent} · 20 partidas')
        ax.tick_params(axis='x',rotation=55,labelsize=8)
    fig.savefig(output/'actions.png',dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    reward_key='charts/episodic_return_mean_last100'
    valid=[r for r in metrics if reward_key in r]
    axes[0].plot([r['global_step'] for r in valid],[r[reward_key] for r in valid],color='#2166ac')
    axes[0].set(xlabel='Passos do treino',ylabel='Retorno médio (até 100 episódios)',title='E0 · PPO estocástico durante treino')
    axes[1].plot([r['global_step'] for r in metrics],[r['losses/entropy'] for r in metrics],color='#762a83')
    axes[1].axhline(math.log(19),ls='--',color='gray',label='Uniforme: ln(19)')
    axes[1].set(xlabel='Passos do treino',ylabel='Entropia (nats)',title='Distribuição da política no treino')
    axes[1].legend()
    fig.savefig(output/'training.png',dpi=170)
    plt.close(fig)
    first100 = next((r for r in valid if r.get('charts/num_episodes',0)>=100),None)
    detail = dict(run=str(args.run),team=args.team,summary=rows,
                  first_100_episodes=first100,last_update=metrics[-1],
                  notes=['20 matches/opponent, one training seed; Wilson intervals concern match-level wins.',
                         'Check, diagnostics and anchor-vs-anchor games excluded from agent statistics.'])
    (output/'summary.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
    print(json.dumps(detail,indent=2))


if __name__ == '__main__':
    main()
