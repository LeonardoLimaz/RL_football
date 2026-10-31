"""Intervene on recorded requests to check whether they changed ball motion.

Replays original actions twice: unchanged and replacing the candidate's request
group with idle. Baseline replay must reproduce recorded states. A difference
supports local causal influence, not perfect precision/recall or exact credit.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arena.match import _make_engine
from core.file_io import atomic_write_json
from core.football_events import analyze, EventConfig
from scripts.collect_event_validation import collect, snapshot


def register_fixtures():
    import gfootball.scenarios
    path = str(Path(__file__).resolve().parent/'event_scenarios')
    if path not in gfootball.scenarios.__path__:
        gfootball.scenarios.__path__.append(path)


def replay(case, rows, event, suppress):
    left = case['side'] == 'left'
    env = _make_engine(int(left), int(not left), case['seed'], case['scenario'], False, None)
    end = min(len(rows)-1, event['kick_step']+4)
    replaced = set(event['request_steps']) if suppress else set()
    output = []
    max_error = 0.
    try:
        raw = env.reset()[0]
        for row in rows[:end+1]:
            if not suppress:
                for key in ('ball','ball_direction','left_team','right_team','score','active','ball_owned_team','ball_owned_player','game_mode'):
                    error = float(np.max(np.abs(np.asarray(raw[key])-np.asarray(row['before'][key]))))
                    max_error = max(max_error, error)
                    if error > 1e-6:
                        raise AssertionError(f"Baseline replay mismatch {case['id']} step {row['step']} {key}: {error}")
            action = 0 if row['step'] in replaced else row['action']
            obs, _, done, _ = env.step([action])
            raw = obs[0]
            if row['step'] >= event['kick_step']:
                output.append(dict(step=row['step'], ball=list(map(float,raw['ball'])), score=list(map(int,raw['score']))))
            if done:
                break
    finally:
        env.close()
    return dict(states=output, max_baseline_error=max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/d4_event_validation'))
    args = parser.parse_args()
    root = args.root
    register_fixtures()
    fixture_root = root/'assist_fixtures'
    fixture_root.mkdir(exist_ok=True)
    fixtures = [dict(id=f'assist_empty_left_{seed}',scenario='d4_pass_empty',policy='pass_then_shoot',
                     seed=seed,side='left',limit=200) for seed in (17,29,43)]
    atomic_write_json(fixture_root/'plan.json',dict(cases=fixtures, fixture_sha256=hashlib.sha256(
        Path('scripts/event_scenarios/d4_pass_empty.py').read_bytes()).hexdigest()))
    for case in fixtures:
        collect(case, fixture_root)
    analysis = json.loads((root/'analysis/summary.json').read_text())
    plan = json.loads((root/'plan.json').read_text())
    cases = {c['id']:(root,c) for c in plan['cases']}
    selections = list(analysis['counterfactual_cases'])
    fixture_summary = []
    for case in fixtures:
        cases[case['id']] = (fixture_root,case)
        rows = [json.loads(s) for s in (fixture_root/(case['id']+'.jsonl')).read_text().splitlines()]
        events = analyze(rows)
        atomic_write_json(fixture_root/(case['id']+'.events.json'),events)
        fixture_summary.append(dict(case=case['id'],score=rows[-1]['after']['score'],events=events))
        selections.extend(dict(case=case['id'],event=e) for e in events if e['kind']=='kick_candidate')
    out = root/'counterfactuals'
    out.mkdir(exist_ok=True)
    signature = dict(selections=selections,detector_sha256=analysis['detector_sha256'],config=asdict(EventConfig()),
                     intervention='Replace entire near-ball request group with idle; keep other recorded actions',
                     criterion='Max XY ball difference > 0.005 in kick step through kick+4; baseline tolerance 1e-6')
    assert signature['detector_sha256']==hashlib.sha256(Path('core/football_events.py').read_bytes()).hexdigest()
    if (out/'plan.json').exists():
        assert json.loads((out/'plan.json').read_text())==signature
    else:
        atomic_write_json(out/'plan.json',signature)
    results = []
    for selected in selections:
        case_id, event = selected['case'], selected['event']
        path = out/f"{case_id}_{event['id']}.json"
        if path.exists():
            results.append(json.loads(path.read_text())); continue
        folder,case = cases[case_id]
        rows = [json.loads(s) for s in (folder/(case_id+'.jsonl')).read_text().splitlines()]
        baseline = replay(case,rows,event,False)
        counter = replay(case,rows,event,True)
        paired = [(a,b) for a,b in zip(baseline['states'],counter['states']) if a['step']==b['step']]
        difference = max((float(np.linalg.norm(np.asarray(a['ball'][:2])-np.asarray(b['ball'][:2]))) for a,b in paired),default=0.)
        result = dict(selected, baseline=baseline,counterfactual=counter,max_ball_xy_difference=difference,
                      supported=difference>.005)
        atomic_write_json(path,result)
        results.append(result)
        print(f"{case_id} event {event['id']}: ball difference={difference:.6f}",flush=True)
    atomic_write_json(out/'summary.json',dict(results=results,fixture_summary=fixture_summary,
        supported=sum(r['supported'] for r in results),tested=len(results),
        warning='Selected diagnostic events, not an unbiased precision/recall estimate. Request group, not exact command index.'))


if __name__=='__main__':
    main()
