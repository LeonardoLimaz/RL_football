"""Analyze D1 with paired differences clustered by environment seed."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def outcome(row, metric):
    gf,ga=row['goals_for'],row['goals_against']
    return {'goal_difference':gf-ga, 'win_rate':int(gf>ga),
            'points_per_match':3*int(gf>ga)+int(gf==ga)}[metric]


def summarize(rows, opponent, variant):
    counts=Counter()
    for row in rows:
        counts.update(row['behavior'])
    return dict(opponent=opponent,variant=variant,matches=len(rows),
                wins=sum(r['goals_for']>r['goals_against'] for r in rows),
                draws=sum(r['goals_for']==r['goals_against'] for r in rows),
                losses=sum(r['goals_for']<r['goals_against'] for r in rows),
                goals_for=sum(r['goals_for'] for r in rows),
                goals_against=sum(r['goals_against'] for r in rows),
                **{m:float(np.mean([outcome(r,m) for r in rows]))
                   for m in ('goal_difference','win_rate','points_per_match')},
                pass_requests=counts['pass_requests'],pass_with_ball=counts['pass_with_ball'],
                shot_requests=counts['shot_requests'],shot_with_ball=counts['shot_with_ball'],
                passes_with_ball_per_1000_steps=1000*counts['pass_with_ball']/counts['steps'],
                shots_with_ball_per_1000_steps=1000*counts['shot_with_ball']/counts['steps'])


def paired_effect(rows, metric):
    # Keep both sides and all three action-seed repeats together inside each
    # environment-seed block. Never count repeated controls as extra samples.
    effects=[]
    for seed in sorted({r['env_seed'] for r in rows}):
        sample=[outcome(r,metric) for r in rows if r['env_seed']==seed and r['mode']=='sampling']
        greedy=[outcome(r,metric) for r in rows if r['env_seed']==seed and r['mode']=='argmax']
        assert len(sample)==6 and len(greedy)==2
        effects.append(float(np.mean(sample)-np.mean(greedy)))
    effects=np.array(effects)
    rng=np.random.default_rng(4242)
    boot=effects[rng.integers(0,len(effects),size=(10000,len(effects)))].mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(metric=metric,sampling_minus_argmax=float(effects.mean()),
                ci95_low=float(lo),ci95_high=float(hi),seed_effects=effects.tolist(),
                method='Paired percentile cluster bootstrap: 10 environment seeds, 10000 resamples, RNG 4242')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--label',default='D1')
    args=parser.parse_args()
    schedule=json.loads((args.results/'schedule.json').read_text())
    rows=[json.loads(s) for s in (args.results/'matches.jsonl').read_text().splitlines()]
    tasks={t['id']:t for t in schedule['tasks']}
    assert len(rows)==len(tasks)==160
    assert len({r['id'] for r in rows})==160
    for row in rows:
        assert all(row[k]==v for k,v in tasks[row['id']].items())
        assert row['match']['steps']==3001 and not row['match']['forfeit']
        assert row['behavior']['steps']==3001
    out=args.results/'analysis'
    out.mkdir(exist_ok=True)
    summaries,effects=[],[]
    for opponent in ('random','builtin'):
        selected=[r for r in rows if r['opponent']==opponent]
        summaries.append(summarize([r for r in selected if r['mode']=='argmax'],opponent,'argmax'))
        for repeat in range(3):
            summaries.append(summarize([r for r in selected if r['repeat']==repeat],opponent,f'sampling_{repeat}'))
        summaries.append(summarize([r for r in selected if r['mode']=='sampling'],opponent,'sampling_all'))
        effects.extend(dict(opponent=opponent,**paired_effect(selected,metric))
                       for metric in ('goal_difference','win_rate','points_per_match'))
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    payload=dict(summary=summaries,paired_effects=effects,training_seeds=1,
                 independent_environment_seed_blocks=10,sampling_repeats=3)
    (out/'summary.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
    colors=['#2166ac','#d95f02']
    for i,metric in enumerate(('goal_difference','points_per_match')):
        for j,variant in enumerate(('argmax','sampling_all')):
            data=[s for s in summaries if s['variant']==variant]
            bars=axes[i].bar(np.arange(2)+(j-.5)*.36,[s[metric] for s in data],.36,
                            label='Argmax (20 jogos/adversário)' if j==0 else 'Amostragem (60 jogos/adversário)',color=colors[j])
            axes[i].bar_label(bars,fmt='%.2f',padding=3)
        axes[i].set(xticks=range(2),xticklabels=['random','builtin'],
                    ylabel='Saldo médio por partida' if i==0 else 'Pontos por partida (3/1/0)')
        axes[i].axhline(0,color='gray',lw=.8)
        axes[i].margins(y=.2)
    fig.suptitle(args.label+' · mesmos pesos, regra de seleção diferente')
    axes[0].legend(loc='upper center',bbox_to_anchor=(1.1,-.15),ncol=2,fontsize=9)
    fig.savefig(out/'comparison.png',dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,metric,label in zip(axes,('goal_difference','points_per_match'),('Diferença de saldo médio','Diferença de pontos/partida')):
        selected=[e for e in effects if e['metric']==metric]
        values=np.array([e['sampling_minus_argmax'] for e in selected])
        errors=np.array([[v-e['ci95_low'] for v,e in zip(values,selected)],
                         [e['ci95_high']-v for v,e in zip(values,selected)]])
        ax.errorbar(values,np.arange(2),xerr=errors,fmt='o',color='#762a83',capsize=5)
        ax.axvline(0,ls='--',color='gray')
        ax.set(yticks=range(2),yticklabels=['random','builtin'],xlabel=label+' (amostragem − argmax)',ylim=(-.5,1.5))
    fig.suptitle(args.label+' · IC95% por bootstrap pareado de 10 seeds de ambiente')
    fig.savefig(out/'paired_effects.png',dpi=170); plt.close(fig)
    print(json.dumps(payload,indent=2))


if __name__=='__main__':
    main()
