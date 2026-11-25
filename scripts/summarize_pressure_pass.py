"""Tabulate observed opportunities and paired, verified local replays."""
from collections import Counter
import csv
import shutil

import numpy as np
from core.file_io import atomic_write_json
from scripts.run_opponent_study import read


def write_table(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, report, tasks):
    games = [read(root/f'{s}-{side}.json') for s,side in tasks]
    counts = sum((Counter(g['counts']) for g in games), Counter())
    actions = sum((Counter(g['actions']) for g in games), Counter())
    p = [v for game in games for v in game['probabilities']]
    cases = [r for g in games for r in g['cases']]
    valid = [r for r in cases if r['reproduced']]
    for r in valid:
        if any(r['original'][k] != value for k,value in r['observed'].items()):
            raise ValueError('Identical state sequence produced different outcomes')
    metrics = ('loss','retained','advanced','target_received','completed','requested')
    variants = ('original','direct','aimed')
    seeds = sorted({s for s,side in tasks})
    indices = np.random.default_rng(174).integers(len(seeds), size=(20000,len(seeds)))
    n_per_seed = np.array([sum(r['seed']==s for r in valid) for s in seeds])
    denominator = n_per_seed[indices].sum(1)
    outcomes, paired = {}, {}
    switches = {}
    for variant in variants:
        outcomes[variant] = {m:sum(r[variant][m] for r in valid) for m in metrics}
        if variant == 'original' or not valid:
            continue
        switches[variant] = dict(prevented=sum(r['original']['loss'] and not r[variant]['loss'] for r in valid),
            introduced=sum(not r['original']['loss'] and r[variant]['loss'] for r in valid))
        paired[variant] = {}
        for m in metrics[:4]:
            by_seed = np.array([sum(r[variant][m]-r['original'][m] for r in valid if r['seed']==s) for s in seeds])
            diff = by_seed[indices].sum(1)[denominator>0] / denominator[denominator>0]
            paired[variant][m] = dict(delta=by_seed.sum().item()/len(valid),
                                     ci95=np.quantile(diff,[.025,.975]).tolist())
    flatten = []
    for r in cases:
        row = {k:v for k,v in r.items() if not isinstance(v,dict)}
        for v in ('observed', *variants):
            row.update({f'{v}_{k}':value for k,value in r[v].items()})
        flatten.append(row)
    write_table(report/'possessions.csv', flatten)
    write_table(report/'games.csv', [dict(seed=g['seed'],side=g['side'],gf=g['score'][0],ga=g['score'][1],
        steps=g['steps'],archive_match=g['archived_match'],owned=g['counts'].get('owned',0),
        pressure=g['counts'].get('pressure',0),lanes=g['counts'].get('lane',0),cases=len(g['cases']),
        observed_losses=sum(r['observed']['loss'] for r in g['cases'])) for g in games])
    lineage = {}
    for name in ('imitation','mappo','before_defensive_fit','current'):
        key = 'probability' if name=='current' else 'probability_'+name
        action = 'original_action' if name=='current' else 'action_'+name
        if cases:
            lineage[name] = dict(mean_mass=float(np.mean([r[key] for r in cases])),
                                 passes=sum(r[action] in (9,10,11) for r in cases))
    atomic_write_json(report/'summary.json', dict(games=len(games),archive_matches=sum(g['archived_match'] for g in games),
        gf=sum(g['score'][0] for g in games),ga=sum(g['score'][1] for g in games), counts=counts, actions=actions,
        probability=dict(mean=float(np.mean(p)),median=float(np.median(p)),p95=float(np.quantile(p,.95)),
                         maximum=max(p)) if p else None, possessions=len(cases), verified=len(valid),
        observed={m:sum(r['observed'][m] for r in cases) for m in metrics[:4]}, outcomes=outcomes,paired=paired,
        switches=switches,lineage=lineage, first_with_forward_gain=sum(r['gain']>=.05 for r in cases)))
    shutil.copyfile(root/'protocol.json', report/'protocol.json')
    if valid:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8,3.8))
        labels = ['Decisão original','Passe direto','Orientar e passar']
        for i,(variant,label) in enumerate(zip(variants,labels)):
            ax.bar(np.arange(3)+(i-1)*.24, [100*outcomes[variant][m]/len(valid) for m in metrics[:3]],
                   width=.23,label=label)
        ax.set(xticks=range(3),xticklabels=['Perda de posse','Posse ao final','Avanço com posse'],
               ylabel='Percentual das jogadas',ylim=(0,100),title=f'{len(valid)} jogadas reproduzidas contra o template')
        ax.legend(frameon=False,ncol=3)
        ax.spines[['top','right']].set_visible(False)
        fig.tight_layout()
        fig.savefig(report/'desfechos.png',dpi=160)
        plt.close(fig)
