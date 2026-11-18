"""Exporta o checkpoint de imitação (BC ou DAgger) do E10 como submissão da arena e roda o arena.check.

    python -m scripts.export_e10 --checkpoint runs/e10/bc_seed97/checkpoint_gs0.pt --out submissions/e10_bc_seed97

Reaproveita ``export_policy`` e ``validate_export`` do DB5 (scripts/db5_runtime.py): a política exportada é o
argmax do ator (determinística) e o probe compara o modelo original com o export. Com ``--full-matches`` roda
também as partidas completas contra random e builtin.
"""
import argparse
from copy import deepcopy
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--full-matches', action='store_true', help='roda também as partidas completas do arena.check')
    args = parser.parse_args()
    from core.checkpoint import load_checkpoint
    from networks.db5_ippo import DB5Policy
    from scripts.db5_export_io import export_policy
    from scripts.db5_runtime import validate_export
    model = DB5Policy()
    model.load_state_dict(load_checkpoint(args.checkpoint)['algorithm']['model'])
    export_policy(deepcopy(model), args.out, args.checkpoint)
    validate_export(deepcopy(model), args.out)
    if args.full_matches:
        validate_export(deepcopy(model), args.out, full_matches=True)
    print('EXPORT_OK', args.out, flush=True)


if __name__ == '__main__':
    main()
