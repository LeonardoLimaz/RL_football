"""Summarize the paired E0/E2 arena comparison and its behavior diagnostics."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.summarize_d1 import outcome, summarize
from scripts.summarize_football_evaluation import ACTIONS


def paired_effect(rows, metric, baseline_label='E0', candidate_label='E2'):
    effects=[]
    for seed in sorted({r['env_seed'] for r in rows}):
        baseline=[outcome(r,metric) for r in rows if r['env_seed']==seed and r['variant']==baseline_label]
        candidate=[outcome(r,metric) for r in rows if r['env_seed']==seed and r['variant']==candidate_label]
        assert len(baseline)==len(candidate)==2
        effects.append(np.mean(candidate)-np.mean(baseline))
    effects=np.asarray(effects)
    boot=effects[np.random.default_rng(2602).integers(0,len(effects),(10000,len(effects)))].mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(metric=metric,candidate_minus_baseline=float(effects.mean()),ci95_low=float(lo),ci95_high=float(hi),
                seed_effects=effects.tolist(),method='Paired percentile bootstrap, environment-seed blocks, 10000 resamples, RNG 2602')


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--baseline-run',type=Path,required=True)
    parser.add_argument('--candidate-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,help='Optional separate analysis folder (e.g. regression checks)')
    args=parser.parse_args()
    schedule=json.loads((args.results/'schedule.json').read_text())
    labels=schedule.get('labels',dict(baseline='E0',candidate='E2',reference=None))
    baseline_label,candidate_label=labels['baseline'],labels['candidate']
    variants=((baseline_label,'#2166ac'),(candidate_label,'#d95f02'))
    tasks={t['id']:t for t in schedule['tasks']}
    rows=read_jsonl(args.results/'matches.jsonl')
    expected_count=280 if labels.get('reference') else 200
    assert len(rows)==len(tasks)==len({r['id'] for r in rows})==expected_count
    for row in rows:
        assert all(row[k]==v for k,v in tasks[row['id']].items())
        assert row['match']['steps']==3001 and not row['match']['forfeit']
        assert row['behavior']['steps']==3001
        match=row['match']
        assert match['seed']==row['env_seed']
        expected=(match['goals_left'],match['goals_right']) if row['side']=='left' else (match['goals_right'],match['goals_left'])
        assert (row['goals_for'],row['goals_against'])==expected
        policy_name=match['left'] if row['side']=='left' else match['right']
        commands=match['action_counts'][policy_name]
        assert sum(commands.values())==row['behavior']['steps']
        assert sum(commands.get(str(i),0) for i in (9,10,11))==row['behavior']['pass_requests']
        assert commands.get('12',0)==row['behavior']['shot_requests']
    out=args.output or args.results/'analysis'
    out.mkdir(parents=True,exist_ok=True)
    summaries,effects,actions,side_summaries=[],[],[],[]
    opponents=['random','builtin',baseline_label]+([labels['reference']] if labels.get('reference') else [])
    for opponent in opponents:
        selected=[r for r in rows if r['opponent']==opponent]
        for variant in ((candidate_label,) if opponent==baseline_label else (baseline_label,candidate_label)):
            games=[r for r in selected if r['variant']==variant]
            assert len(games)==40
            summary=summarize(games,opponent,variant)
            possessed=sum(r['behavior']['controlled_has_ball'] for r in games)
            steps=sum(r['behavior']['steps'] for r in games)
            summary.update(controlled_has_ball_steps=possessed,
                           controlled_has_ball_fraction=possessed/steps)
            summaries.append(summary)
            for side in ('left','right'):
                side_games=[r for r in games if r['side']==side]
                assert len(side_games)==20
                side_summaries.append(dict(side=side,**summarize(side_games,opponent,variant)))
            counts=Counter()
            for row in games:
                policy_name=row['match']['left'] if row['side']=='left' else row['match']['right']
                counts.update(row['match']['action_counts'][policy_name])
            for i,name in enumerate(ACTIONS):
                actions.append(dict(variant=variant,opponent=opponent,action=i,name=name,
                                    count=counts[str(i)],fraction=counts[str(i)]/sum(counts.values())))
        if opponent!=baseline_label:
            effects.extend(dict(opponent=opponent,**paired_effect(selected,metric,baseline_label,candidate_label))
                           for metric in ('goal_difference','win_rate','points_per_match'))
    for name,data in [('summary.csv',summaries),('actions.csv',actions),('by_side.csv',side_summaries)]:
        with (out/name).open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    payload=dict(labels=labels,summary=summaries,by_side=side_summaries,paired_effects=effects,environment_seed_blocks=20,training_seeds=1)
    (out/'summary.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
    for ax,metric,label in zip(axes,('goal_difference','points_per_match'),('Saldo médio por partida','Pontos por partida (3/1/0)')):
        for j,(variant,color) in enumerate(variants):
            data=[s for s in summaries if s['variant']==variant and s['opponent'] in ('random','builtin')]
            bars=ax.bar(np.arange(2)+(j-.5)*.36,[r[metric] for r in data],.36,label=variant,color=color)
            ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set(xticks=range(2),xticklabels=['random','builtin'],ylabel=label)
        ax.axhline(0,color='gray',lw=.8); ax.margins(y=.22); ax.legend()
    fig.suptitle(f'{baseline_label} × {candidate_label} · 40 jogos por agente/adversário · mesmas seeds e lados')
    fig.savefig(out/'comparison.png',dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,metric,label in zip(axes,('goal_difference','points_per_match'),('Diferença de saldo médio','Diferença de pontos/partida')):
        selected=[e for e in effects if e['metric']==metric and e['opponent'] in ('random','builtin')]
        values=np.array([e['candidate_minus_baseline'] for e in selected])
        error=np.array([[v-e['ci95_low'] for v,e in zip(values,selected)],
                        [e['ci95_high']-v for v,e in zip(values,selected)]])
        ax.errorbar(values,np.arange(2),xerr=error,fmt='o',capsize=5,color='#762a83')
        ax.axvline(0,ls='--',color='gray')
        ax.set(yticks=range(2),yticklabels=['random','builtin'],xlabel=label+f' ({candidate_label} − {baseline_label})',ylim=(-.5,1.5))
    fig.suptitle('IC95% · bootstrap pareado em 20 blocos de seeds de ambiente')
    fig.savefig(out/'paired_effects.png',dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for path,label,color in ((args.baseline_run,baseline_label,'#2166ac'),(args.candidate_run,candidate_label,'#d95f02')):
        history=read_jsonl(path/'metrics.jsonl')
        key='football/scoring_mean_last100' if any('football/scoring_mean_last100' in r for r in history) else 'charts/episodic_return_mean_last100'
        data=[r for r in history if key in r]
        axes[0].plot([r['global_step'] for r in data],[r[key] for r in data],label=label,color=color)
        if label==candidate_label:
            bonus_key=next((k for k in ('credit/bonus_mean_last100','football/bonus_mean_last100')
                            if any(k in r for r in history)),None)
            bonus_data=[r for r in history if bonus_key is not None and bonus_key in r]
            if bonus_data:
                axes[1].plot([r['global_step'] for r in bonus_data],[r[bonus_key] for r in bonus_data],color=color)
            else:
                axes[1].text(.5,.5,'Bônus não registrado',ha='center',transform=axes[1].transAxes)
    axes[0].set(xlabel='Passos do run fornecido',ylabel='Saldo médio, últimos até 100 episódios',title='Treino · placar sem bônus'); axes[0].legend()
    axes[1].set(xlabel='Passos do run fornecido',ylabel='Bônus médio por episódio',title=f'{candidate_label} · recompensa adicional')
    fig.savefig(out/'training.png',dpi=170); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(11,7),constrained_layout=True)
    for ax,opponent in zip(axes,('random','builtin')):
        for j,(variant,color) in enumerate(variants):
            data=[a for a in actions if a['variant']==variant and a['opponent']==opponent]
            ax.bar(np.arange(19)+(j-.5)*.4,[100*a['fraction'] for a in data],.4,label=variant,color=color)
        ax.set(xticks=range(19),xticklabels=ACTIONS,ylabel='% dos comandos',title=f'Ações contra {opponent} · 40 partidas por agente')
        ax.tick_params(axis='x',rotation=55,labelsize=8); ax.legend()
    fig.savefig(out/'actions.png',dpi=170); plt.close(fig)
    report=[f'# Avaliação: {candidate_label} × {baseline_label}',
            f'\n{len(rows)} partidas completas, sem forfeit. Uma seed de treino; 20 seeds de ambiente e ambos os lados.',
            '\n| Agente | Adversário | V | E | D | Gols pró–contra | Saldo/jogo |',
            '|---|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        report.append(f"| {s['variant']} | {s['opponent']} | {s['wins']} | {s['draws']} | {s['losses']} | {s['goals_for']}–{s['goals_against']} | {s['goal_difference']:.3f} |")
    report.extend(['\n## Diferenças de saldo: candidato menos controle',
                   '\nIC95% exploratório por bootstrap pareado em blocos de seed. Não mede variação entre novos treinos.',
                   '\n| Adversário | Diferença | IC95% |', '|---|---:|---|'])
    for e in effects:
        if e['metric']=='goal_difference':
            report.append(f"| {e['opponent']} | {e['candidate_minus_baseline']:+.3f} | [{e['ci95_low']:+.3f}; {e['ci95_high']:+.3f}] |")
    report.extend(['\n## Comandos com posse', '\nPedidos de ação, não finalizações ou passes concluídos.',
                   '\n| Agente | Adversário | Chutes com posse | Passes com posse |', '|---|---|---:|---:|'])
    for s in summaries:
        report.append(f"| {s['variant']} | {s['opponent']} | {s['shot_with_ball']} | {s['pass_with_ball']} |")
    report.extend(['\n![Comparação](comparison.png)', '\n![Incerteza](paired_effects.png)',
                   '\n![Ações](actions.png)', '\n![Treino dos runs fornecidos](training.png)',
                   '\nAs curvas usam apenas os runs fornecidos; em um currículo, os runs anteriores estão preservados separadamente.'])
    (out/'results.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps(payload,indent=2))


if __name__=='__main__':
    main()
