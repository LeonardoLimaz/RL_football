"""Aggregate the BC seed study: per-seed score vs builtin, paired against the fixed E8 policy.

E8 is one deterministic checkpoint, so its score is repeated for every seed and the
paired difference is BC_seed - E8 on the same game seeds. Bootstrap is over BC seeds.
"""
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
        variants = {'e8': [], 'bc': []}
        for seed in SEEDS:
            for name, key in (('e8', f'e8_{mode}'), ('bc', f'bc_s{seed}_{mode}')):
                path = out / 'agg' / f'{name}_{mode}_s{seed}.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({'builtin': summary[key]['game_vs_builtin']}))
                variants[name].append(str(path))
        result = aggregate(variants, 'builtin', 'score')
        report[mode] = result
        (out / f'aggregate_{mode}.md').write_text(markdown(result))
        print(mode); print(markdown(result))
    (out / 'aggregate.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
