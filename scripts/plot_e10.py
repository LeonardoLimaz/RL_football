"""Figuras do E10 a partir de dados já gravados (nenhuma simulação nova).

    python -m scripts.plot_e10 --out results/e10/figures

1. Treino do currículo contra o controle (seeds 113, 167, 211): fração de jogos completos com vitória
   por janela de episódios, e fase do currículo ao longo dos passos.
2. Imitação: acerto e recall do chute na validação por época (BC) e por iteração (DAgger).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (113, 167, 211)


def episodes(arm, seed):
    path = ROOT / f'runs/e10/night_{arm}_seed{seed}/episodes.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def curves(out):
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(13, 3.8), constrained_layout=True, sharey=True)
    for ax, seed in zip(axes, SEEDS):
        for arm, color, label in (('control', '#2474b5', 'Controle'), ('curriculum', '#d16816', 'Currículo')):
            rows = [r for r in episodes(arm, seed) if r['scenario'] == '5_vs_5']  # só jogo completo
            if len(rows) < 10:
                continue
            steps = np.array([r['global_step'] for r in rows])
            wins = np.array([float(r['score'][0] > r['score'][1]) for r in rows])
            window = max(5, len(rows) // 12)
            smooth = np.convolve(wins, np.ones(window) / window, mode='valid')
            ax.plot(steps[window - 1:], smooth, color=color, label=label)
        ax.set(title=f'seed {seed}', xlabel='passos de treino', ylim=(0, 1))
    axes[0].set_ylabel('vitórias em jogo completo (média móvel)')
    axes[0].legend(fontsize=8)
    fig.suptitle('E10 · treino com PPO a partir do E8: currículo e controle')
    fig.savefig(out / 'curvas_curriculo.png', dpi=160)
    plt.close(fig)


def imitation(out):
    bc = json.loads((ROOT / 'runs/e10/bc_seed97/bc_summary.json').read_text())['history']
    dag = json.loads((ROOT / 'runs/e10/dagger_seed97/dagger_summary.json').read_text())['iterations']
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    axes[0].plot([h['epoch'] for h in bc], [h['val_accuracy'] for h in bc], label='acerto')
    axes[0].plot([h['epoch'] for h in bc], [h['val_shoot_recall'] for h in bc], label='recall do chute')
    axes[0].set(title='BC (seed 97): validação por época', xlabel='época', ylim=(0.5, 1))
    axes[0].legend(fontsize=8)
    axes[1].plot([d['iteration'] for d in dag], [d['val_accuracy'] for d in dag], marker='o', label='acerto')
    axes[1].plot([d['iteration'] for d in dag], [d['val_shoot_recall'] for d in dag], marker='o', label='recall do chute')
    axes[1].set(title='DAgger (seed 97): validação por iteração', xlabel='iteração', ylim=(0.5, 1))
    axes[1].legend(fontsize=8)
    fig.savefig(out / 'curvas_imitacao.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/e10/figures')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    curves(args.out)
    imitation(args.out)
    print('figuras em', args.out)


if __name__ == '__main__':
    main()
