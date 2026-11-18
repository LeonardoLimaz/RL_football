"""Agrega o estudo de seeds do BC: placar por seed contra o builtin, pareado com a política E8 fixa.

O E8 é um único checkpoint determinístico, então o placar dele se repete em todas as seeds e a
diferença pareada é BC_seed - E8 nas mesmas sementes de jogo. O bootstrap é sobre as seeds do BC.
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
