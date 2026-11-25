"""Display the deepest forward pass condition reached during pressured possessions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.diagnose_diagonal_lanes import REPORT
from scripts.run_opponent_study import read


def main():
    groups = read(REPORT/'summary.json')['groups']
    keys = ('template-original','template-support','v2-original','v2-support')
    values = np.array([groups[k]['stages'] for k in keys])
    rates = values * 100 / values.sum(1)[:,None]
    labels = ('Ninguém à frente','Impedimento estimado','Receptor marcado',
              'Rival junto ao portador','Bloqueio no trajeto','Linha livre')
    colors = ('#41688a','#96572f','#b28a3e','#bb5663','#805d98','#2a886a')
    fig,ax = plt.subplots(figsize=(9.8,4.0),layout='constrained')
    left = np.zeros(len(keys))
    for i,(label,color) in enumerate(zip(labels,colors)):
        ax.barh(range(len(keys)),rates[:,i],left=left,label=label,color=color)
        left += rates[:,i]
    ax.set(xlim=(0,100),xlabel='Percentual das posses sob pressão',yticks=range(len(keys)),
           yticklabels=['Template · original','Template · apoio','Regras v2 · original','Regras v2 · apoio'],
           title='Por que a linha de passe à frente não abriu?')
    ax.invert_yaxis()
    ax.spines[['right','top']].set_visible(False)
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False)
    fig.savefig(REPORT/'causas.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    main()
