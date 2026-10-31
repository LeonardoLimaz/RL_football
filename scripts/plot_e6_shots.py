"""Plot D5 diagnostic counts and contact origins from saved evidence."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path('results/d5_e6_shots/analysis')
    data=json.loads((root/'summary.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    fields=['shot_requests','shot_with_ball','contacts','advanced_central_contacts']
    colors={'control':'#2474b5','credit':'#d16816'}
    for i,row in enumerate(data['aggregate']):
        bars=axes[0].bar(np.arange(4)+(i-.5)*.36,[row[k] for k in fields],.36,label=row['arm'],color=colors[row['arm']])
        axes[0].bar_label(bars,padding=3,fontsize=9)
    axes[0].set(yscale='symlog',ylim=(0,max(r['shot_requests'] for r in data['aggregate'])*4),
                xticks=range(4),xticklabels=['Pedidos\nde chute','Pedidos\ncom posse','Contatos\ncandidatos','Contatos na\nregião avançada'],
                ylabel='Contagem · escala symlog',title='6 partidas por agente contra builtin')
    axes[0].legend()
    ax=axes[1]
    ax.plot([-1,1,1,-1,-1],[-.42,-.42,.42,.42,-.42],color='#69767a')
    ax.axvline(0,color='#aaa',lw=.8)
    ax.add_patch(plt.Rectangle((.6,-.2),.4,.4,color='#c9dbba',alpha=.4))
    for arm,color in colors.items():
        contacts=[c for c in data['contacts'] if c['arm']==arm]
        ax.scatter([c['ball_x'] for c in contacts],[c['ball_y'] for c in contacts],
                   label=arm,color=color,alpha=.75,s=34,marker='o' if arm=='control' else 'x')
    ax.annotate('Ataque →',(.65,.46))
    ax.set(xlim=(-1.05,1.05),ylim=(-.5,.52),xlabel='x relativo ao time',ylabel='y normalizado',
           title='Origem dos contatos candidatos · ambos os lados espelhados')
    ax.legend(loc='lower left'); ax.set_aspect('equal')
    fig.suptitle('D5 · E6 congelado · 3 seeds × 2 lados · candidatos não são chutes no alvo')
    fig.savefig(root/'shot_diagnostic.png',dpi=170)
    plt.close(fig)


if __name__=='__main__': main()
