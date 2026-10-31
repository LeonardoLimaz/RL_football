"""D3: E4 argmax/sampling, frozen weights, durable per-match results."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json
from scripts.run_curriculum_experiment import command, experiment_lock


def main():
    root = Path('results/d3_e4_selection')
    root.mkdir(parents=True, exist_ok=True)
    exports = Path('submissions/d3_e4_selection')
    with experiment_lock(root):
        state = json.loads(Path('runs/experiments/e4_observation_seed1/state.json').read_text())
        if not (exports/'validation.json').exists():
            command('scripts/prepare_d1_exports.py', '--run', state['arms']['features']['run'],
                    '--reference', 'submissions/e4_observation_seed1_features', '--out', exports)
        for mode in ('argmax', 'sampling'):
            check = root/f'check_{mode}.json'
            if not check.exists():
                command('-m', 'arena.check', exports/mode, '--json', check)
            assert json.loads(check.read_text())['verdict'] == 'PASS'
        command('scripts/compare_action_selection.py', '--submissions', exports, '--out', root,
                '--seed-start', 2026110800, '--workers', 4, '--probabilities', '--stop-file', root/'STOP')
        if (root/'STOP').exists():
            (root/'STOP').unlink()
            atomic_write_json(root/'status.json', dict(state='paused'))
            return
        command('scripts/summarize_d1.py', '--results', root, '--label', 'D3 · E4')
        rows = [json.loads(line) for line in (root/'matches.jsonl').read_text().splitlines()]
        summaries = []
        for opponent in ('random', 'builtin'):
            for mode in ('argmax', 'sampling'):
                selected = [r for r in rows if r['opponent'] == opponent and r['mode'] == mode]
                for condition in ('possession', 'near_ball', 'possession_shooting_zone'):
                    n = sum(r['behavior'].get(condition+'_states', 0) for r in selected)
                    summaries.append(dict(opponent=opponent, mode=mode, condition=condition, states=n,
                        **{action+'_probability': sum(r['behavior'].get(condition+'_'+action+'_probability_sum', 0)
                             for r in selected)/n if n else None for action in ('shot', 'pass')}))
        atomic_write_json(root/'analysis/probabilities.json', dict(summary=summaries,
            note='Visited-state means, not a common-state causal comparison. Frames are correlated.'))
        atomic_write_json(root/'status.json', dict(state='completed', matches=len(rows)))


if __name__ == '__main__':
    main()
