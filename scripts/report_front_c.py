"""Summarize paired training seeds, archive the match evidence, and package the selected agent."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

from core.file_io import atomic_write_json
from scripts.db5_runtime import sha


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def report(root):
    root=Path(root)
    plan=read(root/'plan.json')
    cfg=plan['config']
    panel=['builtin']+plan['bootstrap']['opponents']
    out=root/'report'
    out.mkdir(exist_ok=True)
    rows, histories, ranked = [], [], {}
    cost={}
    for seed in cfg['seeds']:
        for arm in ('C0','C1','C2'):
            path=root/'study'/f'seed{seed}'/arm
            pick=read(path/'selection.json')
            for h in pick['history']:
                segment=Path(h['segment'])
                actual={}
                episode_file=segment/'episodes.jsonl'
                if episode_file.exists():
                    for line in episode_file.read_text().splitlines():
                        record=json.loads(line)
                        if record['population_version']!=h['round']:
                            raise ValueError('Episode population version mismatch')
                        opp=record['opponent']
                        actual[opp]=actual.get(opp,0)+1
                metrics=[json.loads(line)['charts/SPS'] for line in (segment/'metrics.jsonl').read_text().splitlines()]
                histories.append(dict(seed=seed,arm=arm,actual_episodes=actual,mean_update_sps=float(np.mean(metrics)),**h))
                cost[str(segment)]=h['seconds']
            for label in ('best','last'):
                scores=read(path/f'test_{label}.json')
                ranked[seed,arm,label]=np.mean([scores[p]['score'] for p in panel])
                for opponent,stats in scores.items():
                    rows.append(dict(seed=seed,arm=arm,policy=label,step=pick[label]['step'],
                        opponent=opponent,**{k:v for k,v in stats.items() if k!='football_counters'}))
    with (out/'matrix.csv').open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    atomic_write_json(out/'populations.json',histories)
    comparisons={}
    for arm,reference in [('C1','C0'),('C2','C1')]:
        diffs=[float(ranked[s,arm,'best']-ranked[s,reference,'best']) for s in cfg['seeds']]
        anchor={}
        for opp in ('builtin',panel[-1]):
            anchor[opp]=float(np.mean([read(root/'study'/f'seed{s}'/arm/'test_best.json')[opp]['score']-
                         read(root/'study'/f'seed{s}'/reference/'test_best.json')[opp]['score'] for s in cfg['seeds']]))
        rng=np.random.default_rng(7091)
        ci=np.percentile(rng.choice(diffs,(10000,len(diffs)),replace=True).mean(axis=1),[2.5,97.5]).tolist()
        adopt=(len(diffs)>=3 and np.mean(diffs)>=cfg['adoption_margin'] and ci[0]>0 and
               min(anchor.values())>=-cfg['max_anchor_drop'])
        comparisons[arm+'-'+reference]=dict(paired=diffs,mean=float(np.mean(diffs)),bootstrap95=ci,
            anchor_differences=anchor,meets_screen=bool(adopt))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    for arm in ('C0','C1','C2'):
        groups=[[h['weights']['builtin'] for h in histories if h['arm']==arm and h['round']==r]
                for r in range(1,cfg['rounds']+1)]
        ax.plot(range(1,cfg['rounds']+1),[np.mean(v) for v in groups],marker='o',label=arm)
    ax.set(xlabel='Rodada de treino',ylabel='Probabilidade média de enfrentar builtin',ylim=(0,1))
    ax.legend(); fig.tight_layout(); fig.savefig(out/'sampling.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    targets=panel+['random',cfg['held_out']]
    positions=np.arange(len(targets))
    for i,arm in enumerate(('C0','C1','C2')):
        means=[np.mean([r['score'] for r in rows if r['opponent']==p and r['arm']==arm and r['policy']=='best']) for p in targets]
        ax.bar(positions+(i-1)*.23,means,width=.23,label=arm)
    ax.set_xticks(positions,['builtin','B0 meio','B0 final','random','template'])
    ax.set(ylabel='Score médio no teste',ylim=(0,1)); ax.legend()
    fig.tight_layout(); fig.savefig(out/'opponents.png',dpi=150); plt.close(fig)
    # Preserve all match-level observations, including adaptation and validation banks.
    games=0
    game_seconds=0.
    with gzip.open(out/'games.jsonl.gz','wt',encoding='utf-8') as stream:
        for p in sorted((root/'games').rglob('match_*.json')):
            item=read(p)
            stream.write(json.dumps(dict(bank=p.relative_to(root).parts[1],**item))+'\n')
            games+=1
            game_seconds+=item['wall_seconds']
    winner=read(root/'selected.json')
    summary=dict(comparisons=comparisons,seeds=cfg['seeds'],selected=winner['submission'],
                 selected_step=winner['step'],official=read(root/'final_check.json')['verdict'],
                 distinct_evaluation_games=games,game_seconds_sum=game_seconds,
                 study_training_segment_seconds_sum=sum(cost.values()),
                 seed_scores=[dict(seed=s,arm=a,policy=l,score=float(v)) for (s,a,l),v in ranked.items()])
    atomic_write_json(out/'summary.json',summary)
    lines=['# Frente C — resultado do experimento','',
        f'Base {cfg["base"]}. B0 gerado do zero com {cfg["b0_steps"]:,} transições. '
        f'{cfg["rounds"]*cfg["round_steps"]:,} transições por continuação; seeds {cfg["seeds"]}.',
        '', '| Comparação | Diferenças pareadas de score | Média | IC95%* | Atingiu o critério? |',
        '|---|---|---:|---|---|']
    for name,c in comparisons.items():
        lines.append(f'| {name} | '+', '.join(f'{x:+.3f}' for x in c['paired'])+
                     f' | {c["mean"]:+.3f} | [{c["bootstrap95"][0]:+.3f}, {c["bootstrap95"][1]:+.3f}] | '+
                     ('sim' if c['meets_screen'] else 'não')+' |')
    lines.extend(['','*Bootstrap dos pares de seeds de treino. Poucas sementes limitam a precisão. Todas as continuações compartilham a mesma inicialização B0.',
        '',f'Submissão escolhida por validação: `{winner["submission"]}`. Verificador oficial: {summary["official"]}.',
        '',f'{games} jogos de avaliação distintos. A matriz inclui o marco selecionado e o último, ambos os lados, random e o adversário reservado arena/template.',
        '', '![Amostragem](sampling.png)','', '![Adversários](opponents.png)','',
        'Os testes A/B+C dependem dos candidatos congelados das outras frentes. Os mesmos jogos reaproveitados entre braços não ampliam o tamanho da amostra independente.'])
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return out


def package(root, destination):
    """Create a new immutable evidence directory without overwriting existing user data."""
    out=report(root)
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    for p in out.iterdir():
        shutil.copy2(p,destination/p.name)
    for name in ('plan.json','selected.json','final_check.json','bootstrap.json','pause-test.json','b0_diversity.json'):
        if (root/name).exists(): shutil.copy2(root/name,destination/name)
    submission=Path(read(root/'selected.json')['submission'])
    shutil.copytree(submission,destination/'agent',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    hashes={p.relative_to(destination).as_posix():sha(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    atomic_write_json(destination/'sha256.json',hashes)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs/front_c'))
    p.add_argument('--package',type=Path)
    a=p.parse_args()
    if a.package: package(a.root,a.package)
    else: report(a.root)
