"""Paired descriptive intervals across match seeds and a chart of the role-switch pilot."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path('runs/role-switch/seed167')
METRICS = ('entries_with_shot','goals_against','goals_for')


def main(possession=False):
    root=Path('runs/possession-study/seed167') if possession else ROOT
    candidate='adjusted' if possession else 'new'
    baselines=('switch','old') if possession else ('old','frozen')
    plan=json.loads((root/'matches/schedule.json').read_text())
    totals=json.loads((root/'comparison.json').read_text())
    rows=[]
    match_rows=[]
    rng=np.random.default_rng(167)
    samples=rng.integers(len(plan['seeds']),size=(10000,len(plan['seeds'])))
    for opponent in plan['opponents']:
        seed_totals={}
        for arm in plan['arms']:
            series=[]
            for seed in plan['seeds']:
                games=[json.loads((root/'matches'/arm/opponent/f'{seed}-{side}.json').read_text())
                       for side in plan['sides']]
                match_rows.extend(games)
                series.append([np.mean([g[k] for g in games]) for k in METRICS])
            seed_totals[arm]=np.asarray(series)
            for j,key in enumerate(METRICS):
                assert np.isclose(seed_totals[arm][:,j].mean(),totals[opponent][arm][key]/totals[opponent][arm]['games'])
        for baseline in baselines:
            diff=seed_totals[candidate]-seed_totals[baseline]
            lo,hi=np.percentile(diff[samples].mean(axis=1),(2.5,97.5),axis=0)
            for j,key in enumerate(METRICS):
                rows.append(dict(opponent=opponent,baseline=baseline,metric=key,delta_per_game=diff[:,j].mean(),
                                 lo=lo[j],hi=hi[j],seeds_lower=int((diff[:,j]<0).sum()),
                                 seeds_equal=int((diff[:,j]==0).sum()),seeds_higher=int((diff[:,j]>0).sum())))
    for filename,records in [('paired.csv',rows),('games.csv',match_rows)]:
        with (root/filename).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    labels={'template':'Template','v2':'Agente de regras v2'}
    fig,axes=plt.subplots(1,2,figsize=(9,3.3),sharey=True)
    for ax,(opp,title) in zip(axes,labels.items()):
        points=[r for r in rows if r['opponent']==opp and r['baseline']==baselines[0]]
        ax.axvline(0,color='#69777b',lw=1)
        for i,r in enumerate(points):
            ax.plot([r['lo'],r['hi']],[i,i],lw=2,color='#2b5f77')
            ax.scatter(r['delta_per_game'],i,s=43,color='#193e52',zorder=3)
        ax.set(title=title, xlabel='Diferença por partida',yticks=range(3),
               yticklabels=['Entradas com chute','Gols sofridos','Gols marcados'])
        ax.grid(axis='x',alpha=.15)
        for edge in ('top','right','left'): ax.spines[edge].set_visible(False)
    axes[0].invert_yaxis()
    extreme=max(.5,max(abs(r[k]) for r in rows if r['baseline']==baselines[0] for k in ('lo','hi'))*1.1)
    for ax in axes: ax.set_xlim(-extreme,extreme)
    fig.suptitle('Efeito de preservar as decisões com posse' if possession else
                 'Troca de funções em relação ao ajuste com a regra antiga')
    fig.text(.5,.015,'Média e intervalo bootstrap de 95% por semente de partida, com ida e volta pareadas.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.075,1,.94))
    fig.savefig(root/'paired.png',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--possession',action='store_true')
    main(parser.parse_args().possession)
