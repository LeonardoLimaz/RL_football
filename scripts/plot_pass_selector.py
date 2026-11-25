"""Plot paired tournament results and the supervised learning curve."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.collect_pass_selector import REPORT
from scripts.run_opponent_study import read


def main():
    results=read(REPORT/'match_results.json')
    with (REPORT/'training_curve.csv').open(encoding='utf8') as stream:
        curve=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,3,figsize=(12.4,4.0),layout='constrained')
    ax=axes[0]
    epochs=[int(r['epoch']) for r in curve]
    for key,label in [('train_bce','Treino'),('validation_bce','Validação')]:
        ax.plot(epochs,[float(r[key]) for r in curve],label=label)
    ax.set(xlabel='Época',ylabel='Entropia cruzada binária',title='Treino do seletor')
    ax.legend(frameon=False)
    groups=('builtin','template','v2','mappo','panel')
    names=('Builtin','Template','Regras v2','MAPPO','Painel')
    for ax,metric,scale,title in zip(axes[1:],('score','goals_against'),(100,1),
            ('Diferença de score (p.p.)','Diferença de gols sofridos / jogo')):
        for i,group in enumerate(groups):
            data=results['paired'][group][metric]
            lo,hi=np.array(data['ci95'])*scale
            color='#12596e' if group=='panel' else '#637990'
            ax.hlines(i,lo,hi,color=color,linewidth=2)
            ax.plot(scale*data['delta'],i,'o',color=color)
        ax.axvline(0,color='#555555',linestyle=':',linewidth=1)
        ax.set(yticks=range(len(groups)),yticklabels=names,ylim=(4.6,-.6),title=title,xlabel='Seletor menos original · IC 95%')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(REPORT/'resultados.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
