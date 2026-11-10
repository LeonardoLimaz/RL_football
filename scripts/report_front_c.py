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


def package_league(root, destination, selected):
    """Ship the actual opponents, source checkpoints and lightweight run logs with the result."""
    plan = read(root / 'plan.json')
    base = plan['bootstrap']['opponents']
    snapshots = set(base)
    for history in (root / 'study').glob('seed*/C*/population_history.json'):
        for entry in read(history):
            snapshots.update(key for key in entry['weights'] if key != 'builtin')
    references = {}
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    for source in sorted(snapshots):
        original = Path(source)
        target = destination / 'league' / original.relative_to(root).parent
        shutil.copytree(original, target, ignore=ignore)
        shutil.copy2(original.parent / 'official.json', target.parent / (target.name + '-arena.json'))
        references[source] = target.relative_to(destination).as_posix()
    atomic_write_json(destination / 'league.json', references)
    # The evaluator resolves paths relative to the repository working directory.
    opponents = ['builtin', *[(destination / references[p]).as_posix() for p in base],
                 'random', plan['config']['held_out']]
    count = plan['config']['test_seed_count']
    atomic_write_json(destination / 'test-schedule.json',
                      dict(opponents=opponents, seeds=list(range(8300000, 8300000 + count))))
    checkpoint_dir = destination / 'checkpoints'
    checkpoint_dir.mkdir()
    for name, submission in [('b0', base[-1]), ('selected', selected)]:
        info = read(Path(submission) / 'source.json')
        source = Path(info['checkpoint'])
        if sha(source) != info['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed for {submission}')
        shutil.copy2(source, checkpoint_dir / (name + '.pt'))
    for group in ('B0', 'pilot', 'study'):
        for filename in ('config.yml', 'metrics.jsonl', 'episodes.jsonl', 'done.json', 'selection.json'):
            for source in (root / group).rglob(filename):
                target = destination / 'training' / source.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)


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
    overlap = dict(games=0, differing_results=0, wall_seconds_sum=0.)
    for extra in (root / 'parallel-test').glob('*/match_*.json'):
        canonical = root / 'games' / 'test' / extra.parent.name / extra.name
        if not canonical.is_file():
            continue
        left, right = read(extra), read(canonical)
        keys = ('schedule_sha256', 'goals_for', 'goals_against', 'football_counters', 'steps', 'forfeit')
        overlap['games'] += 1
        overlap['differing_results'] += int(any(left[k] != right[k] for k in keys))
        overlap['wall_seconds_sum'] += left['wall_seconds']
    winner=read(root/'selected.json')
    selected_test = None
    for schedule_file in (root / 'games' / 'test').glob('*/schedule.json'):
        if read(schedule_file)['candidate'] == winner['submission']:
            selected_test = read(schedule_file.parent / 'summary.json')
            break
    if selected_test is None:
        raise ValueError('Held-out games for the validation winner are missing')
    summary=dict(comparisons=comparisons,seeds=cfg['seeds'],selected=winner['submission'],
                 selected_step=winner['step'],official=read(root/'final_check.json')['verdict'],
                 selected_test=selected_test,
                 distinct_evaluation_games=games,game_seconds_sum=game_seconds,
                 parallel_test_replays=overlap,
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
        '', '## O que integrar', ''])
    for name, change in [('C1-C0', 'o sorteio adaptativo'), ('C2-C1', 'a inclusão de snapshots próprios sobre C1')]:
        if comparisons[name]['meets_screen']:
            lines.append(f'- {name} atingiu o critério pré-fixado. Levar {change} ao teste integrado.')
        else:
            lines.append(f'- {name} ficou abaixo do critério pré-fixado. Os dados desta série não justificam adotar {change}.')
    lines.extend(['', '## Agente selecionado no teste reservado', '',
                  '| Adversário | V | E | D | Gols pró | Gols contra | Score | Comandos de passe com posse | Comandos de chute com posse |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for opponent, label in zip(targets, ('builtin','B0 intermediário','B0 final','random','template')):
        row = selected_test[opponent]
        events = row['football_counters']
        lines.append(f"| {label} | {row['wins']} | {row['draws']} | {row['losses']} | {row['goals_for']} | "
                     f"{row['goals_against']} | {row['score']:.3f} | {events['owned_pass_commands']} | {events['owned_shot_commands']} |")
    frozen = [selected_test[p] for p in panel[1:]]
    reserved = selected_test[cfg['held_out']]
    counters = reserved['football_counters']
    lines.extend(['', 'Score = (vitórias + 0,5 × empates) / partidas. Os comandos são decisões da política enquanto o jogador controlado tem a bola.',
        '', f"Contra as duas versões de B0, o agente venceu {sum(r['wins'] for r in frozen)} de {sum(r['games'] for r in frozen)} partidas. "
            f"Contra o adversário de regras reservado, venceu {reserved['wins']} de {reserved['games']}, "
            f"com saldo de {reserved['goals_for'] - reserved['goals_against']:+d} gols. "
            f"Nesse confronto, chegou à região avançada em {counters['advanced_owned_steps']} de {counters['owned_steps']} decisões com posse. "
            "Esse adversário controla um jogador e usa os companheiros da IA do jogo. O teste mede a transferência para esse estilo específico.",
        '',f'{games} jogos de avaliação distintos. A matriz inclui o marco selecionado e o último, ambos os lados, random e o adversário reservado arena/template.',
        '', '![Amostragem](sampling.png)','', '![Adversários](opponents.png)','',
        'Os testes A/B+C dependem dos candidatos congelados das outras frentes. Os mesmos jogos reaproveitados entre braços não ampliam o tamanho da amostra independente.'])
    if overlap['games']:
        lines.append(f"Na avaliação paralela, {overlap['games']} partidas também foram executadas pelo processo principal. "
                     f"Em {overlap['differing_results']} delas houve divergência de agenda, placar ou contadores. "
                     "A matriz conta cada confronto uma vez. O custo adicional consta em summary.json.")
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
    package_league(root, destination, str(submission))
    hashes={p.relative_to(destination).as_posix():sha(p) for p in sorted(destination.rglob('*')) if p.is_file()}
    atomic_write_json(destination/'sha256.json',hashes)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs/front_c'))
    p.add_argument('--package',type=Path)
    a=p.parse_args()
    if a.package: package(a.root,a.package)
    else: report(a.root)
