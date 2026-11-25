"""Paired 5v5 tournament evaluation with a frozen actor and 1, 2 or 4 slots."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import shutil

import numpy as np
import torch

from arena.check import run_check
from arena.match import _make_engine
from arena.probe import ProbeRecorder
from core.db5_encoder import encode_raw
from core.file_io import atomic_write_json
from scripts.build_possession_hybrid import ATTACK, OPPONENTS, SWITCH
from scripts.db5_runtime import sha
from scripts.evaluate_population import evaluate, fingerprint
from scripts.run_opponent_study import ORIGINAL, read


ROOT = Path('runs/player-count')
REPORT = Path('reports/jogadores-controlados')
COUNTS = (1, 2, 4)
SEEDS = list(range(17400000, 17400012))
FILES = ('agent.py', 'policy.pt', 'db5_encoder.py', 'DB_FOOTBALL_LICENSE.md')


def export(count):
    folder = ROOT / f'players{count}'
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(ATTACK / name, folder / name)
    (folder / 'manifest.yml').write_text(
        f'team: attack-{count}\ncontrolled_players: {count}\ndeterministic: true\nmembers: []\n',
        encoding='utf-8')
    actor = torch.jit.load(str(ATTACK / 'policy.pt'), map_location='cpu').eval()
    recorder = ProbeRecorder(count)
    for side, slots in enumerate(((count, 0), (0, count))):
        env = _make_engine(*slots, 17399990 + side, '5_vs_5', False, None)
        try:
            obs = env.reset()
            recorder.new_episode()
            for _ in range(240):
                with torch.inference_mode():
                    actions = [int(actor(torch.from_numpy(encode_raw([o]))).argmax()) for o in obs]
                recorder.add(obs, actions)
                obs, _, done, _ = env.step(actions)
                if done:
                    break
        finally:
            env.close()
    recorder.save(folder / 'probe.pkl')
    report = run_check(folder)
    receipt = dict(verdict='PASS' if report.passed else 'FAIL',
                   findings=[asdict(f) for f in report.findings], matches=report.matches)
    atomic_write_json(folder / 'check_full.json', receipt)
    if not report.passed:
        raise RuntimeError(f'Verification failed in {folder}')
    shutil.copyfile(folder / 'check_full.json', REPORT / f'check_{count}.json')
    return folder


def analyze(arms):
    scores, totals, records = {}, {}, []
    for arm in arms:
        directory = ROOT / 'matches' / arm
        totals[arm] = {name: read(directory / 'summary.json')[spec] for name, spec in OPPONENTS.items()}
        scores[arm] = {}
        for index, (opponent, spec) in enumerate(OPPONENTS.items()):
            pairs = []
            for seed in SEEDS:
                sides = []
                for side in ('left', 'right'):
                    game = read(directory / f'match_{index}_{seed}_{side}.json')
                    if (game['opponent'], game['seed'], game['candidate_side']) != (spec, seed, side) or game['forfeit']:
                        raise ValueError(f'Invalid game for {arm}, {opponent}, {seed}, {side}')
                    gf, ga = game['goals_for'], game['goals_against']
                    sides.append(float(gf > ga) + .5 * (gf == ga))
                    records.append(dict(arm=arm, opponent=opponent, seed=seed, side=side,
                                        goals_for=gf, goals_against=ga, steps=game['steps']))
                pairs.append(np.mean(sides))
            scores[arm][opponent] = np.array(pairs)
            if not np.isclose(np.mean(pairs), totals[arm][opponent]['score']):
                raise ValueError(f'Aggregate score disagrees with individual games: {arm}, {opponent}')
        scores[arm]['panel'] = np.mean(list(scores[arm].values()), axis=0)
        shutil.copyfile(directory / 'schedule.json', REPORT / f'schedule_{arm}.json')
    with (REPORT / 'games.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    rng = np.random.default_rng(174)
    indices = rng.integers(len(SEEDS), size=(20000, len(SEEDS)))
    comparison, eligible = {}, []
    for arm in arms:
        comparison[arm] = {}
        for opponent, series in scores[arm].items():
            diff = series - scores['players4'][opponent]
            interval = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
            comparison[arm][opponent] = dict(score=series.mean(), delta=diff.mean(), ci95=interval.tolist())
        if arm in ('players1', 'players2'):
            wins = sum(comparison[arm][o]['delta'] > 1e-9 for o in OPPONENTS)
            if wins >= 2 and comparison[arm]['panel']['delta'] > 1e-9:
                eligible.append(arm)
    best = max(eligible, key=lambda arm: comparison[arm]['panel']['score'], default=None)
    atomic_write_json(REPORT / 'comparison.json', dict(totals=totals, paired=comparison,
                                                      selected_for_training=best, games=len(records)))
    plot(comparison)
    print('Selected for matched training:', best, flush=True)


def plot(comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = {'players1': '1 jogador', 'players2': '2 jogadores',
             'players4': '4 jogadores', 'mappo': 'MAPPO de referência'}
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(4)
    for index, (arm, label) in enumerate(names.items()):
        values = [100 * comparison[arm][o]['score'] for o in (*OPPONENTS, 'panel')]
        ax.bar(x + (index - 1.5) * .2, values, width=.19, label=label)
    ax.set(xticks=x, xticklabels=['Builtin', 'Template', 'Regras v2', 'Média'],
           ylabel='Score (%)', ylim=(0, 100), title='Política congelada em partidas de 5×5')
    ax.legend(ncol=2, frameon=False)
    ax.spines[['right', 'top']].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT / 'score.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if fingerprint(ATTACK.as_posix()) != read(SWITCH / 'matches/schedule.json')['hashes'][ATTACK.as_posix()]:
        raise ValueError('The original attack policy has changed')
    if sha(ATTACK / 'db5_encoder.py') != sha('core/db5_encoder.py'):
        raise ValueError('Reference and exported encoders differ')
    REPORT.mkdir(parents=True, exist_ok=True)
    arms = {f'players{count}': export(count) for count in COUNTS}
    arms['mappo'] = ORIGINAL
    for arm, candidate in arms.items():
        print(f'Evaluating {arm}', flush=True)
        evaluate(candidate.as_posix(), list(OPPONENTS.values()), SEEDS, ROOT / 'matches' / arm, args.workers)
    analyze(arms)


if __name__ == '__main__':
    main()
