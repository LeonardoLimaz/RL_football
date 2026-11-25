"""Plot the progression of a validation goal conceded by the initial MAPPO."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse

from scripts.analyze_template_goals import OUT, analyze


def main():
    path = OUT / 'gs0/match_1_15000000_left.npz'
    goals, _ = analyze(path)
    goal = next(g for g in goals if g.get('regain_x', -1) > 0 and g.get('defenders') == 0)
    start, end = goal['regain'], goal['entry_frame']
    with np.load(path) as d:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, t, title in zip(axes, [start, end], ['Recuperação do template', 'Entrada no setor defensivo']):
            ax.add_patch(Rectangle((-1, -.42), 2, .84, facecolor='#f0f5ef', edgecolor='#688071'))
            ax.axvline(0, color='#acbbae', lw=.8)
            for x in (-1, .83):
                ax.add_patch(Rectangle((x, -.21), .17, .42, fill=False, edgecolor='#9bab9c'))
            ax.add_patch(Ellipse((0,0), .18,.18, fill=False, edgecolor='#9bab9c'))
            for team, color, marker, label in [('left', '#1c538b', 'o', 'MAPPO'), ('right', '#b24832', '^', 'Template')]:
                pts = d[team+'_team'][t]
                field = d[team+'_team_roles'][t] != 0
                ax.scatter(*pts[field].T, c=color, marker=marker, s=55, label=label, zorder=3)
                ax.scatter(*pts[~field].T, facecolor='none', edgecolor=color, marker='s', s=46, zorder=3)
            if t == end:
                traj = d['ball'][start:end+1, :2]
                ax.plot(*traj.T, color='#534a3e', lw=1.1, alpha=.65, label='Trajeto da bola')
            ax.scatter(*d['ball'][t, :2], color='#ffd45a', edgecolor='#322c20', marker='*', s=125, label='Bola', zorder=4)
            ax.set(xlim=(-1.04,1.04), ylim=(.46,-.46), aspect='equal', title=f'{title} · passo {t}')
            ax.set_axis_off()
        fig.suptitle('Gol sofrido pelo MAPPO inicial · nosso gol fica à esquerda', fontsize=14)
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5,.09))
        fig.text(.5,.03, f'Semente 15000000, MAPPO à esquerda. Quadrados vazados indicam os goleiros. Gol no passo {goal["goal_frame"]}.', ha='center', fontsize=9)
        fig.tight_layout(rect=(0,.17,1,.91))
        fig.savefig(OUT/'gol-exemplo.png', dpi=170, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    main()
