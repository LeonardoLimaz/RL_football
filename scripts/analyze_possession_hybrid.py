"""Archive results and estimate score differences, pairing seeds and pitch sides."""
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT=Path('runs/possession-hybrid')
REPORT=Path('reports/hibrido-posse')


def write_rows(name, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (REPORT/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    plan=json.loads((ROOT/'matches/schedule.json').read_text())
    totals=json.loads((ROOT/'comparison.json').read_text())
    schedule=plan['seeds']
    rng=np.random.default_rng(173)
    samples=rng.integers(len(schedule),size=(20000,len(schedule)))
    scores,results,games={},[],[]
    for opponent in plan['opponents']:
        scores[opponent]={}
        for arm in plan['candidates']:
            series=[]
            for seed in schedule:
                pair=[json.loads((ROOT/'matches'/arm/opponent/f'{seed}-{side}.json').read_text()) for side in plan['sides']]
                games.extend(pair)
                series.append(np.mean([r['wins']+.5*r['draws'] for r in pair]))
            scores[opponent][arm]=np.asarray(series)
            assert np.isclose(np.mean(series),totals[opponent][arm]['score'])
    # Equal weight per style. Resampling the same seed keeps all styles and sides paired.
    scores['panel']={arm:np.mean([scores[o][arm] for o in plan['opponents']],axis=0) for arm in plan['candidates']}
    for opponent,by_arm in scores.items():
        for baseline in ('mappo','attack','defense'):
            d=by_arm['hybrid']-by_arm[baseline]
            lo,hi=np.percentile(d[samples].mean(axis=1),[2.5,97.5])
            results.append(dict(opponent=opponent,baseline=baseline,hybrid_score=np.mean(by_arm['hybrid']),
                                baseline_score=np.mean(by_arm[baseline]),delta=d.mean(),lo=lo,hi=hi,
                                better_seeds=int((d>1e-9).sum()),worse_seeds=int((d< -1e-9).sum())))
    write_rows('games.csv',games)
    write_rows('paired.csv',results)
    for p in (ROOT/'matches/schedule.json',ROOT/'comparison.json',ROOT/'routing.json',ROOT/'submission/check_full.json'):
        shutil.copyfile(p,REPORT/p.name)
    fig,ax=plt.subplots(figsize=(8.6,3.6))
    opponents=['builtin','template','v2','panel']
    names={'hybrid': 'Híbrido','mappo':'MAPPO candidato','attack':'Política de ataque','defense':'Política de defesa'}
    for i,(arm,color) in enumerate(zip(names,['#19649a','#283741','#bf6c23','#508569'])):
        ax.bar(np.arange(4)+(i-1.5)*.19,[100*scores[o][arm].mean() for o in opponents],width=.18,color=color,label=names[arm])
    ax.set(ylim=(0,100),xticks=np.arange(4),xticklabels=['Builtin','Template','Regras v2','Média dos três'],ylabel='Score (%)')
    ax.set_title('Desempenho nas mesmas partidas de 5×5')
    ax.legend(ncol=4,frameon=False,fontsize=9,loc='upper center')
    ax.spines[['right','top']].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT/'score.png',dpi=170,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
