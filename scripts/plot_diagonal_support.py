"""Plot paired effects from the completed diagonal-support study."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.run_opponent_study import read
from scripts.test_diagonal_support import REPORT


def main():
    paired = read(REPORT/'summary.json')['paired']
    fig, axes = plt.subplots(1,2,figsize=(8.6,3.0),layout='constrained')
    for ax,metric,title in zip(axes,('forward_rate','score'),('Posses com passe livre à frente','Score da partida')):
        for i,(opp,color) in enumerate((('template','#226783'),('v2','#a65328'))):
            data = paired[opp][metric]
            lo,hi = (100*v for v in data['ci95'])
            ax.hlines(i,lo,hi,color=color,linewidth=2)
            ax.plot(100*data['delta'],i,'o',color=color)
        ax.axvline(0,color='#555555',linestyle=':',linewidth=1)
        ax.set(yticks=[0,1],yticklabels=['Template','Regras v2'],ylim=(1.6,-.6),
               title=title,xlabel='Diferença em pontos percentuais')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Efeito do apoio diagonal e intervalo pareado de 95%')
    fig.savefig(REPORT/'efeito.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
