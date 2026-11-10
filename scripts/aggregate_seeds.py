"""Aggregate per-seed evaluation summaries into IQM + bootstrap 95% CI.

Each variant is a list of ``summary.json`` files (as written by
``train_db5.gate``), ONE PER TRAINING SEED, in the same seed order for every
variant. Paired differences are computed against the first variant.

    python -m scripts.aggregate_seeds --opponent builtin --metric score \
        --variant direct runs/a/evaluations/final_gs1/summary.json runs/b/... \
        --variant curriculum runs/c/evaluations/final_gs1/summary.json runs/d/... \
        --out results/e10/aggregate.json
"""
import argparse
import json
from pathlib import Path

from core.file_io import atomic_write_json
from core.seed_stats import paired_difference, summarize

MIN_SEEDS = 5


def seed_metric(summary, opponent, metric):
    """Per-seed scalar from one summary.json (games are pooled within a seed)."""
    row = summary[opponent]
    games = row['games']
    if games < 1:
        raise ValueError(f'No games against {opponent}')
    if metric == 'win_rate':
        return row['wins'] / games
    if metric == 'score':  # win=1, draw=0.5: robust to the many draws seen in E8/E9
        return (row['wins'] + 0.5 * row['draws']) / games
    if metric == 'goal_diff':
        return (row['goals_for'] - row['goals_against']) / games
    raise ValueError(f'Unknown metric: {metric}')


def aggregate(variants, opponent, metric, n_boot=10000, seed=0):
    values = {}
    for name, paths in variants.items():
        values[name] = [seed_metric(json.loads(Path(p).read_text()), opponent, metric) for p in paths]
    sizes = {len(v) for v in values.values()}
    if len(sizes) != 1:
        raise ValueError(f'Variants must have the same number of seeds: { {k: len(v) for k, v in values.items()} }')
    n = sizes.pop()
    names = list(values)
    result = dict(opponent=opponent, metric=metric, seeds=n, n_boot=n_boot,
                  warning=None if n >= MIN_SEEDS else f'Only {n} seeds (< {MIN_SEEDS}): exploratory, not a conclusion',
                  variants={k: dict(per_seed=v, **summarize(v, n_boot, seed)) for k, v in values.items()},
                  paired_vs_first={})
    for name in names[1:]:
        result['paired_vs_first'][name] = paired_difference(values[name], values[names[0]], n_boot, seed)
    return result


def markdown(result):
    lines = [f"Opponent `{result['opponent']}`, metric `{result['metric']}`, {result['seeds']} seeds "
             f"(bootstrap over seeds, {result['n_boot']} resamples)."]
    if result['warning']:
        lines.append(f"**WARNING:** {result['warning']}")
    lines += ['', '| Variant | IQM | 95% CI | Mean | Min | Max |', '|---|---:|---|---:|---:|---:|']
    for name, s in result['variants'].items():
        lines.append(f"| {name} | {s['iqm']:.3f} | [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] | "
                     f"{s['mean']:.3f} | {s['min']:.3f} | {s['max']:.3f} |")
    for name, s in result['paired_vs_first'].items():
        lines.append(f"\nPaired difference `{name}` − first variant: IQM {s['iqm']:+.3f}, "
                     f"95% CI [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variant', nargs='+', action='append', metavar=('NAME', 'SUMMARY'), required=True)
    parser.add_argument('--opponent', default='builtin')
    parser.add_argument('--metric', choices=['win_rate', 'score', 'goal_diff'], default='score')
    parser.add_argument('--n-boot', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    variants = {}
    for name, *paths in args.variant:
        if not paths:
            parser.error(f'variant {name} has no summary files')
        if name in variants:
            parser.error(f'duplicate variant {name}')
        variants[name] = paths
    result = aggregate(variants, args.opponent, args.metric, args.n_boot, args.seed)
    print(markdown(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.out, result)
        args.out.with_suffix('.md').write_text(markdown(result), encoding='utf-8')


if __name__ == '__main__':
    main()
