"""Aggregate paired recovery and defensive outcomes for the loose-ball study."""
from itertools import product
import shutil

import numpy as np

from core.file_io import atomic_write_json
from scripts.study_early_support import ROOT,REPORT,ARMS,SEEDS,OPPONENTS
from scripts.summarize_pressure_pass import write_table


COUNTS = ('recoveries','ahead','free_lane','pressured_at_recovery','designated_recoveries',
          'designated_ahead','eligible_frames','early_changes','contests','contest_wins',
          'pressured_possessions','lane_possessions','pass_requests')
METRICS = {'ahead_rate':('ahead','recoveries'), 'runner_rate':('designated_ahead','designated_recoveries'),
           'recovery_lane_rate':('free_lane','recoveries'), 'pressure_lane_rate':('lane_possessions','pressured_possessions'),
           'goals_against_per_game':('ga','games'),'goals_for_per_game':('gf','games'),'score':('points','games')}


def summarize(games):
    expected = set(product(SEEDS,('left','right'),OPPONENTS,ARMS))
    rows, events = [], []
    for g in games:
        key = {k:g[k] for k in ('seed','side','opponent','arm')}
        expected.remove(tuple(key.values()))
        counts = {k:g['counts'].get(k,0) for k in COUNTS}
        if g['steps']!=3001 or counts['recoveries']!=len(g['events']) or counts['ahead']!=sum(e['stage']>=1 for e in g['events']):
            raise ValueError(f'Invalid game or recovery count: {key}')
        if key['arm']!='early' and counts['early_changes']:
            raise ValueError('Early commands in control')
        rows.append(dict(**key,steps=g['steps'],games=1,gf=g['gf'],ga=g['ga'],points=g['score'],**counts))
        events.extend(dict(**key,**e) for e in g['events'])
    if expected:
        raise ValueError('Missing games')
    idx = np.random.default_rng(178).integers(len(SEEDS),size=(20000,len(SEEDS)))
    result,comparisons = {},{}
    for opp in OPPONENTS:
        result[opp] = {}
        draws = {}
        for arm in ARMS:
            group=[g for g in rows if g['opponent']==opp and g['arm']==arm]
            total={k:sum(g[k] for g in group) for k in ('games','gf','ga','points',*COUNTS)}
            total.update(wins=sum(g['points']==1 for g in group),draws=sum(g['points']==.5 for g in group),
                         losses=sum(g['points']==0 for g in group))
            draws[arm]={}
            for metric,(num,den) in METRICS.items():
                per_seed=np.array([[sum(g[k] for g in group if g['seed']==s) for k in (num,den)] for s in SEEDS])
                samples=per_seed[idx].sum(axis=1)
                total[metric] = total[num]/total[den] if total[den] else None
                draws[arm][metric] = np.divide(samples[:,0],samples[:,1],where=samples[:,1]>0,
                                               out=np.full(len(samples),np.nan))
            result[opp][arm]=total
        comparisons[opp]={}
        for metric in METRICS:
            diff=draws['early'][metric]-draws['after'][metric]
            early,after=result[opp]['early'][metric],result[opp]['after'][metric]
            if early is not None and after is not None:
                comparisons[opp][metric]=dict(delta=early-after,ci95=np.nanquantile(diff,[.025,.975]).tolist())
    REPORT.mkdir(parents=True,exist_ok=True)
    write_table(REPORT/'games.csv',rows)
    write_table(REPORT/'recoveries.csv',events)
    atomic_write_json(REPORT/'summary.json',dict(totals=result,early_minus_after=comparisons))
    shutil.copyfile(ROOT/'protocol.json',REPORT/'protocol.json')
    plot(comparisons)


def plot(comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.1),layout='constrained')
    for ax,metric,scale,title,units in zip(axes,('ahead_rate','goals_against_per_game'),(100,1),
            ('Companheiro à frente na recuperação','Gols sofridos por partida'),
            ('Diferença em pontos percentuais','Diferença em gols por partida')):
        for i,(opp,color) in enumerate((('template','#226783'),('v2','#a65328'))):
            data=comparisons[opp][metric]
            lo,hi=np.array(data['ci95'])*scale
            ax.hlines(i,lo,hi,color=color,linewidth=2)
            ax.plot(scale*data['delta'],i,'o',color=color)
        ax.axvline(0,color='#555555',linestyle=':',linewidth=1)
        ax.set(yticks=[0,1],yticklabels=['Template','Regras v2'],ylim=(1.5,-.5),title=title,xlabel=units)
        ax.spines[['right','top']].set_visible(False)
    fig.suptitle('Antecipar a corrida durante a disputa · diferença e IC pareado de 95%')
    fig.savefig(REPORT/'efeito.png',dpi=170)
    plt.close(fig)
