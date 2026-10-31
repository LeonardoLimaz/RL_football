"""Apply frozen event hypotheses to the D4 diagnostic corpus."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json
from core.football_events import EventConfig, analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/d4_event_validation'))
    args = parser.parse_args()
    root = args.root
    out = root/'analysis'
    out.mkdir(exist_ok=True)
    plan = json.loads((root/'plan.json').read_text())
    summary = []
    selected = []
    for case in plan['cases']:
        if not (root/(case['id']+'.json')).exists():
            continue
        rows = [json.loads(s) for s in (root/(case['id']+'.jsonl')).read_text().splitlines()]
        events = analyze(rows)
        atomic_write_json(out/(case['id']+'.events.json'), events)
        counts = Counter(e['kind'] for e in events)
        commands = Counter('shot' if r['action']==12 else 'pass' for r in rows if r['action'] in (9,10,11,12))
        kinds = Counter(e['kick_kind'] for e in events if e['kind']=='kick_candidate')
        summary.append(dict(case=case['id'], seed=case['seed'], policy=case['policy'], side=case['side'],
                            steps=len(rows), score=rows[-1]['after']['score'], commands=dict(commands),
                            kick_candidates=dict(kinds), events=dict(counts)))
        # Predeclared deterministic sampling, covering negatives/first touch/both sides.
        chosen = [e for e in events if e['kind']=='kick_candidate'][:2]
        selected.extend(dict(case=case['id'], event=e) for e in chosen)
    payload = dict(config=asdict(EventConfig()), summary=summary, counterfactual_cases=selected,
                   detector_sha256=hashlib.sha256(Path('core/football_events.py').read_bytes()).hexdigest(),
                   calibration='Only close_shoot_left_17 and pass_script_left_17 inspected to set thresholds; 29/43 held out',
                   warning='Candidates, not official events. No reward or learning update.')
    atomic_write_json(out/'summary.json', payload)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
