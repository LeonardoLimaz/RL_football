"""Show the first attributed goal in this replay with the tracked defender in the shot corridor."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scripts.analyze_cover_shots import OUT, analyze


def main():
    path=OUT/'guided_final/16200000-left.npz'
    rows,_=analyze(path)
    row=next(r for r in rows if r['goal']>=0 and r.get('same_in_lane'))
    start,end,defender=row['entry'],row['shot'],row['defender']
    with np.load(path) as d:
        fig,axes=plt.subplots(2,1,figsize=(8,5.6))
        for ax,t,title in zip(axes,(start,end),('Entrada do atacante','Contato de chute')):
            ax.add_patch(Rectangle((-1,-.42),1,.84,color='#f3f6ed',zorder=0))
            ax.plot([-.83,-.83],[-.21,.21],color='#a5b79d')
            ax.plot([-1,-1],[-.044,.044],color='#536077',lw=5)
            pos=d['left_team'][t]
            ax.scatter(*pos[defender],s=110,c='#174f79',label='Defensor acompanhado',zorder=4)
            attacker=d['ball'][t,:2]
            ax.scatter(*attacker,s=95,marker='*',c='#d68212',edgecolor='black',linewidth=.6,label='Bola',zorder=5)
            if t==end:
                for trace,col,label in [(d['left_team'][start:end+1,defender,:],'#174f79','Trajeto do defensor'),
                                         (d['ball'][start:end+1,:2],'#d68212','Trajeto da bola')]:
                    ax.plot(*trace.T,c=col,lw=2,label=label)
                # Exclude the post-goal frame (which may already be the next kickoff).
                flight=d['ball'][t:row['goal'],:2]
                ax.plot(*flight.T,c='#5d526d',lw=1.8,ls='--',label='Bola após o chute')
            ax.set(xlim=(-1.02,-.4),ylim=(.12,-.09),aspect='equal',title=f'{title} · passo {t}')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
        fig.suptitle('O defensor recua enquanto o atacante se aproxima do gol',fontsize=14)
        handles,labels=axes[-1].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.04),fontsize=9)
        fig.text(.5,.017,f'MAPPO com orientação · semente 16200000 · nosso gol à esquerda · gol no passo {row["goal"]}',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.17,1,.95))
        fig.savefig(OUT/'lance.png',dpi=165,bbox_inches='tight')
        plt.close(fig)


if __name__=='__main__':
    main()
