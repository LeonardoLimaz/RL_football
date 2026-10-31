"""D5: frozen E6 5v5 shot diagnostics; no policy or reward changes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json
from core.football_events import analyze
from scripts.collect_event_validation import collect
from scripts.compare_football_models import fingerprint
from scripts.run_curriculum_experiment import experiment_lock


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def owns(raw):
    return raw['ball_owned_team']==0 and raw['ball_owned_player']==raw['active']


def geometry(raw, player=None):
    player=raw['active'] if player is None else player
    ball=np.asarray(raw['ball'][:2]); pos=np.asarray(raw['left_team'][player])
    opponents=np.asarray(raw['right_team'])
    velocity=np.asarray(raw['ball_direction'][:2])
    goal=np.array([1.,0.])-ball
    return dict(ball_x=float(ball[0]),ball_y=float(ball[1]),
                player_ball_distance=float(np.linalg.norm(ball-pos)),
                nearest_opponent=float(np.linalg.norm(opponents-pos,axis=1).min()),
                own_half=bool(ball[0]<0),advanced_central=bool(ball[0]>=.6 and abs(ball[1])<=.2),
                velocity_toward_goal=float(velocity@goal)>0,
                velocity_x=float(velocity[0]))


def summarize(root, plan):
    out=root/'analysis'; out.mkdir(exist_ok=True)
    previous={r['id']:r for r in read_rows(Path('results/e6_credit_seed1/matches.jsonl'))}
    summaries=[]; all_contacts=[]; selected=[]
    for case in plan['cases']:
        rows=read_rows(root/(case['id']+'.jsonl'))
        meta=json.loads((root/(case['id']+'.json')).read_text())
        assert len(rows)==3001 and rows[-1]['done']
        old=previous[case['arena_id']]
        assert meta['score']==[old['goals_for'],old['goals_against']], (case['id'],meta['score'],old)
        commands=Counter(str(r['action']) for r in rows)
        policy_name=old['match']['left' if case['side']=='left' else 'right']
        assert dict(commands)==old['match']['action_counts'][policy_name]
        events=analyze(rows)
        atomic_write_json(out/(case['id']+'.events.json'),events)
        kicks=[e for e in events if e['kind']=='kick_candidate' and e['kick_kind']=='shot']
        credited={e['kick_step'] for e in events if e['kind']=='goal_credit_candidate'}
        shot_rows=[r for r in rows if r['action']==12]
        owned=[r for r in shot_rows if owns(r['before'])]
        linked={s for e in kicks for s in e['request_steps']}
        contacts=[]
        for e in kicks:
            after=rows[e['step']]['after']
            endings=[x for x in events if x['kind'] in ('flight_recovered','flight_unresolved') and x.get('kick_step')==e['step']]
            end=endings[0] if endings else None
            result='goal_attributed' if e['step'] in credited else (
                f"recovered_{end['recovering_team']}_{end['recovering_player']}" if end and end['kind']=='flight_recovered'
                else end['reason'] if end else 'unresolved')
            item=dict(case=case['id'],arm=case['arm'],side=case['side'],event=e,
                      **geometry(rows[e['step']]['before'],e['player']),
                      post_velocity_toward_goal=geometry(after,e['player'])['velocity_toward_goal'],
                      post_velocity_x=float(after['ball_direction'][0]),outcome=result,
                      outcome_step=end['step'] if end else None)
            contacts.append(item)
        all_contacts.extend(contacts)
        bursts=[]; burst=[]
        for r in rows:
            if r['action']==12 and owns(r['before']):
                if burst and (r['step']!=burst[-1]['step']+1 or r['before']['active']!=burst[-1]['before']['active']):
                    bursts.append(burst); burst=[]
                burst.append(r)
            elif burst:
                bursts.append(burst); burst=[]
        if burst: bursts.append(burst)
        summaries.append(dict(case=case['id'],arm=case['arm'],side=case['side'],seed=case['seed'],
            score=meta['score'],steps=len(rows),shot_requests=len(shot_rows),shot_with_ball=len(owned),
            shot_without_ball=len(shot_rows)-len(owned),shot_near_ball=sum(geometry(r['before'])['player_ball_distance']<=.05 for r in shot_rows),
            owned_request_bursts=len(bursts),max_owned_burst=max(map(len,bursts),default=0),
            owned_requests_linked=sum(r['step'] in linked for r in owned),
            contacts=len(kicks),unambiguous_contacts=sum(not e['ambiguous'] for e in kicks),
            own_half_contacts=sum(c['own_half'] for c in contacts),
            advanced_central_contacts=sum(c['advanced_central'] for c in contacts),
            toward_goal_contacts=sum(c['post_velocity_toward_goal'] for c in contacts),
            outcomes=dict(Counter(c['outcome'] for c in contacts)),events=dict(Counter(e['kind'] for e in events)),
            arena_score_and_command_counts_match=True))
        # At most one first unambiguous contact per arm/side: fixed rule, not best outcome.
        if not any(s['arm']==case['arm'] and s['side']==case['side'] for s in selected):
            first=next((c for c in contacts if not c['event']['ambiguous']),None)
            if first:
                selected.append(dict(case=case['id'],arm=case['arm'],side=case['side'],event=first['event']))
    aggregates=[]
    for arm in ('control','credit'):
        group=[s for s in summaries if s['arm']==arm]
        contacts=[s for s in all_contacts if s['arm']==arm]
        numeric=('shot_requests','shot_with_ball','shot_without_ball','shot_near_ball','owned_request_bursts',
                 'owned_requests_linked','contacts','unambiguous_contacts','own_half_contacts','advanced_central_contacts','toward_goal_contacts')
        aggregates.append(dict(arm=arm,games=len(group),**{k:sum(s[k] for s in group) for k in numeric},
            max_owned_burst=max(s['max_owned_burst'] for s in group),
            nearest_opponent_median=float(np.median([c['nearest_opponent'] for c in contacts])) if contacts else None,
            outcomes=dict(Counter(c['outcome'] for c in contacts))))
    atomic_write_json(out/'summary.json',dict(matches=summaries,aggregate=aggregates,contacts=all_contacts,
        replay_selection=selected,warning='Heuristic contacts; descriptive 3-seed subset of existing E6 evaluation. Distances in normalized GRF coordinates, not meters. No official shots-on-target or save labels.'))
    print(json.dumps(aggregates,indent=2),flush=True)
    return selected


def interventions(root, plan, selections):
    from scripts.validate_event_counterfactuals import replay
    folder=root/'counterfactuals'; folder.mkdir(exist_ok=True)
    cases={c['id']:c for c in plan['cases']}; results=[]
    for choice in selections:
        case=cases[choice['case']]; event=choice['event']
        path=folder/(case['id']+'.json')
        if path.exists():
            results.append(json.loads(path.read_text())); continue
        rows=read_rows(root/(case['id']+'.jsonl'))
        base=replay(case,rows,event,False); counter=replay(case,rows,event,True)
        assert [x['step'] for x in base['states']]==[x['step'] for x in counter['states']]
        difference=max(float(np.linalg.norm(np.asarray(a['ball'][:2])-np.asarray(b['ball'][:2])))
                       for a,b in zip(base['states'],counter['states']))
        result=dict(choice,baseline=base,counterfactual=counter,max_ball_xy_difference=difference,supported=difference>.005)
        atomic_write_json(path,result); results.append(result)
    atomic_write_json(folder/'summary.json',dict(tested=len(results),supported=sum(r['supported'] for r in results),
        results=results,warning='First unambiguous contact per arm/side; request-group intervention, not global detector precision.'))


def render(root, plan, selections):
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    from arena.match import _make_engine
    out=root/'replays'; out.mkdir(exist_ok=True)
    cases={c['id']:c for c in plan['cases']}
    for choice in selections:
        case=cases[choice['case']]; step=choice['event']['step']
        destination=out/(case['id']+'.json')
        if destination.exists(): continue
        rows=read_rows(root/(case['id']+'.jsonl'))
        start=max(0,min(choice['event']['request_steps'])-5); stop=min(len(rows),step+46)
        frames=np.linspace(start,stop-1,6,dtype=int).tolist()
        env=_make_engine(int(case['side']=='left'),int(case['side']=='right'),case['seed'],'5_vs_5',True,None)
        samples=[]; error=0.
        try:
            raw=env.reset()[0]
            if start: env.unwrapped.disable_render()
            with imageio.get_writer(str(out/(case['id']+'.mp4')),fps=10,macro_block_size=1) as writer:
                for row in rows[:stop]:
                    for key in ('ball','ball_direction','left_team','right_team','score','active','ball_owned_team','ball_owned_player','game_mode'):
                        delta=float(np.max(np.abs(np.asarray(raw[key])-np.asarray(row['before'][key]))))
                        error=max(error,delta); assert delta<=1e-6,(case['id'],row['step'],key,delta)
                    obs,_,_,_=env.step([row['action']]); raw=obs[0]
                    if row['step']<start: continue
                    frame=Image.fromarray(np.asarray(env.render(mode='rgb_array'),dtype=np.uint8))
                    draw=ImageDraw.Draw(frame); draw.rectangle((0,0,frame.width,24),fill='black')
                    draw.text((5,5),f"{case['arm']} {case['side']} step {row['step']} action {row['action']} contact {step} owner {raw['ball_owned_team']}:{raw['ball_owned_player']}",fill='white')
                    writer.append_data(np.asarray(frame))
                    if row['step'] in frames: samples.append(frame.copy())
            assert len(samples)==6
            canvas=Image.new('RGB',(2*samples[0].width,3*samples[0].height))
            for i,frame in enumerate(samples): canvas.paste(frame,((i%2)*frame.width,(i//2)*frame.height))
            canvas.save(out/(case['id']+'.jpg'),quality=93)
            atomic_write_json(destination,dict(choice,start=start,stop=stop,frames=frames,max_replay_error=error))
            print(f'Rendered {case["id"]}; replay error {error}',flush=True)
        finally: env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/d5_e6_shots'))
    parser.add_argument('--phase',choices=('collect','analyze','verify','render','all'),default='all')
    args=parser.parse_args(); root=args.root; root.mkdir(parents=True,exist_ok=True)
    cases=[dict(id=f'{arm}_{side}_{seed}',arm=arm,side=side,seed=seed,scenario='5_vs_5',limit=3001,
                policy=f'submissions/e6_credit_seed1_{arm}',arena_id=f'{seed-2026111300}-{arm}-builtin-{side}')
           for seed in range(2026111300,2026111303) for arm in ('control','credit') for side in ('left','right')]
    plan=dict(cases=cases,hashes={arm:fingerprint(Path(f'submissions/e6_credit_seed1_{arm}')) for arm in ('control','credit')},
              detector_sha256=hashlib.sha256(Path('core/football_events.py').read_bytes()).hexdigest(),
              selection='First three E6 environment seeds, both arms/sides, builtin; first unambiguous contact per arm/side for intervention/replay',
              geometry='Normalized team-relative coordinates; own half x<0; advanced central x>=0.6 and abs(y)<=0.2. Descriptive thresholds, not shot-quality labels.')
    with experiment_lock(root):
        if (root/'plan.json').exists(): assert json.loads((root/'plan.json').read_text())==plan
        else: atomic_write_json(root/'plan.json',plan)
        def status(state,**kw): atomic_write_json(root/'status.json',dict(state=state,**kw))
        try:
            if args.phase in ('collect','all'):
                with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
                    for offset in range(0,len(cases),4):
                        if (root/'STOP').exists(): status('paused'); return
                        status('collecting',completed=offset,total=len(cases))
                        futures=[pool.submit(collect,c,root) for c in cases[offset:offset+4]]
                        for f in futures: f.result()
            if args.phase=='collect': status('collected',trajectories=len(cases)); return
            status('analyzing'); selected=summarize(root,plan)
            if args.phase in ('verify','all'):
                status('verifying'); interventions(root,plan,selected)
            if args.phase in ('render','all'):
                status('rendering'); render(root,plan,selected)
            status('completed' if args.phase=='all' else args.phase+'_completed',trajectories=len(cases))
        except BaseException as exc:
            status('failed',error=repr(exc)); raise


if __name__=='__main__': main()
