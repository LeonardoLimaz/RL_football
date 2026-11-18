"""Agrega o estudo de seeds do DAgger: DAgger (iteração 4) contra o BC, pareado por seed, e também contra o E8."""
import json
import sys
from pathlib import Path

from scripts.aggregate_seeds import aggregate, markdown

SEEDS = [97, 211, 307, 401, 503]


def main(out='results/e10/bc_seeds'):
    out = Path(out)
    summary = json.loads((out / 'eval/summary.json').read_text())['summary']
    report = {}
    for mode in ('argmax', 'sample'):
        variants = {'bc': [], 'dagger': [], 'e8': []}
        for seed in SEEDS:
            keys = {'bc': f'bc_s{seed}_{mode}', 'dagger': f'dagger_s{seed}_{mode}', 'e8': f'e8_{mode}'}
            for name, key in keys.items():
                path = out / 'agg_dagger' / f'{name}_{mode}_s{seed}.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({'builtin': summary[key]['game_vs_builtin']}))
                variants[name].append(str(path))
        result = aggregate(variants, 'builtin', 'score')
        report[mode] = result
        (out / f'aggregate_dagger_{mode}.md').write_text(markdown(result))
        print(mode); print(markdown(result))
    (out / 'aggregate_dagger.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
