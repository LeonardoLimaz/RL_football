"""D6: diagnose E7 transfer failure without changing training or agents."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.file_io import atomic_write_json

ROOT=Path('results/e7_approach_seed73')
OUT=Path('results/d6_e7_failure')


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def analyze_saved():
    field=[]
    for case in json.loads((ROOT/'field/plan.json').read_text())['cases']:
        trajectory=rows(ROOT/'field'/(case['id']+'.jsonl'))
        meta=json.loads((ROOT/'field'/(case['id']+'.json')).read_text())
        assert hashlib.sha256((ROOT/'field'/(case['id']+'.jsonl')).read_bytes()).hexdigest()==meta['sha256']
        counts=Counter(r['action'] for r in trajectory)
        owned=0; left_owned=0; dx=[]; back=0.; forward=0.; own_goals=[]
        for r in trajectory:
            b,a=r['before'],r['after']; p=b['active']
            possession=b['ball_owned_team']==0 and b['ball_owned_player']==p
            owned+=int(possession); left_owned+=int(possession and r['action']==1)
            if b['active']==a['active']:
                dx.append(a['left_team'][p][0]-b['left_team'][p][0])
            if possession and a['ball_owned_team']==0 and a['ball_owned_player']==p:
                delta=a['ball'][0]-b['ball'][0]; back+=max(0.,-delta); forward+=max(0.,delta)
            if a['score'][1]>b['score'][1]:
                own_goals.append(dict(step=r['step'],before_owner=b['ball_owned_team'],ball_x=b['ball'][0],controlled_possession=possession,action=r['action']))
        field.append(dict(case=case['id'],arm=case['arm'],side=case['side'],score=meta['score'],steps=len(trajectory),
            commands=dict(counts),owned_steps=owned,left_owned_steps=left_owned,forward_owned=forward,backward_owned=back,
            mean_active_dx=float(np.mean(dx)),conceded_events=own_goals))
    training=[]
    for arm in ('control','curriculum'):
        groups=defaultdict(list)
        for path in sorted((Path('runs/e7_approach_seed73')/arm/'batches').glob('*.json')):
            for e in json.loads(path.read_text())['episodes']: groups[(e['phase'],e['scenario'])].append(e)
        for (phase,scenario),episodes in groups.items():
            training.append(dict(arm=arm,phase=phase,scenario=scenario,episodes=len(episodes),steps=sum(e['steps'] for e in episodes),
                goals=sum(e['score']>0 for e in episodes),bonus=sum(e['applied_bonus'] for e in episodes),
                progress_mean=float(np.mean([e['behavior']['max_owned_progress'] for e in episodes]))))
    atomic_write_json(OUT/'saved_analysis.json',dict(field=field,training=training))
    print(json.dumps(training,indent=2))


def replay_and_bank():
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    from arena.match import _make_engine
    from core.football_features import encode_observations
    cases=[c for c in json.loads((ROOT/'field/plan.json').read_text())['cases'] if c['seed']==901000]
    bank=[]; bank_meta=[]; checks=[]
    out=OUT/'replays'; out.mkdir(exist_ok=True)
    for case in cases:
        trajectory=rows(ROOT/'field'/(case['id']+'.jsonl'))
        # Fixed first 160 steps for all four policies/sides, not chosen by outcome.
        env=_make_engine(int(case['side']=='left'),int(case['side']=='right'),case['seed'],'5_vs_5',True,None)
        samples=[]; max_error=0.
        try:
            raw=env.reset()[0]
            with imageio.get_writer(str(out/(case['id']+'.mp4')),fps=10,macro_block_size=1) as writer:
                for r in trajectory[:160]:
                    for key in ('ball','ball_direction','left_team','right_team','score','active','ball_owned_team','ball_owned_player','game_mode'):
                        error=float(np.max(np.abs(np.asarray(raw[key])-np.asarray(r['before'][key]))))
                        max_error=max(max_error,error); assert error<=1e-6,(case['id'],r['step'],key,error)
                    if r['step']%10==0:
                        bank.append(encode_observations([raw])[0]); bank_meta.append(dict(case=case['id'],step=r['step'],score=list(map(int,raw['score'])),steps_left=int(raw['steps_left'])))
                    raw=env.step([r['action']])[0][0]
                    if r['step']<160:
                        frame=Image.fromarray(np.asarray(env.render(mode='rgb_array'),dtype=np.uint8))
                        draw=ImageDraw.Draw(frame);draw.rectangle((0,0,frame.width,24),fill='black')
                        draw.text((4,5),f"{case['arm']} {case['side']} step {r['step']} action {r['action']} score {raw['score']}",fill='white')
                        writer.append_data(np.asarray(frame))
                        if r['step'] in (0,31,63,95,127,159): samples.append(frame.copy())
                    elif r['step']==160: env.unwrapped.disable_render()
            assert len(samples)==6
            canvas=Image.new('RGB',(2*samples[0].width,3*samples[0].height))
            for i,frame in enumerate(samples): canvas.paste(frame,((i%2)*frame.width,(i//2)*frame.height))
            canvas.save(out/(case['id']+'.jpg'),quality=92)
            checks.append(dict(case=case['id'],max_replay_error=max_error,steps=160,clip=[0,160]))
        finally: env.close()
    np.savez_compressed(OUT/'common_observations.npz',observations=np.stack(bank))
    atomic_write_json(OUT/'bank.json',dict(selection='Every 10th pre-action state in first 160 steps, seed 901000, both arms/sides; balanced 16 per match. Restricted after later rendered replay diverged.',rows=bank_meta,replays=checks))


def probe():
    import torch
    from core.checkpoint import load_checkpoint
    from scripts.train_episode_credit import make_model
    torch.set_num_threads(1)
    bank=np.load(OUT/'common_observations.npz')['observations']
    meta=json.loads((OUT/'bank.json').read_text())['rows']
    models={'E6':Path('runs/e6_credit_seed1/credit/checkpoint_gs262279.pt'),
            'control':Path('runs/e7_approach_seed73/control/checkpoint_gs394294.pt')}
    models.update({f'curriculum_{p.stem.removeprefix("checkpoint_gs")}':p for p in sorted(Path('runs/e7_approach_seed73/curriculum').glob('checkpoint_gs*.pt'))})
    result=[]
    for label,path in models.items():
        model=make_model().eval(); model.load_state_dict(load_checkpoint(path)['algorithm']['agent_state_dict'])
        for variant in ('original','clock_capped_400','score_zero','clock_and_score'):
            obs=bank.copy()
            # enhanced139 extras: sticky115:125, owns125, free126, clock127, score128.
            # These are synthetic input probes, not valid-match evaluations.
            if variant in ('clock_capped_400','clock_and_score'): obs[:,127]=np.minimum(obs[:,127],400/3000)
            if variant in ('score_zero','clock_and_score'): obs[:,128]=0
            with torch.inference_mode():
                logits=model.policy_logits(torch.from_numpy(obs)); probabilities=logits.softmax(-1).numpy(); actions=logits.argmax(-1).numpy()
            export_matches=None
            if variant=='original' and label in ('E6','control','curriculum_393894'):
                folder='submissions/e6_credit_seed1_credit' if label=='E6' else 'submissions/e7_approach_seed73_'+('control' if label=='control' else 'curriculum')
                policy=torch.jit.load(str(Path(folder)/'weights/policy.pt')).eval()
                with torch.inference_mode(): exported=policy(torch.from_numpy(obs)).numpy()
                assert np.array_equal(exported,actions); export_matches=len(bank)
            for subset,indices in [('all',np.arange(len(bank))),('early_tied',np.array([i for i,r in enumerate(meta) if r['score']==[0,0] and r['step']<=300]))]:
                result.append(dict(model=label,checkpoint=str(path),variant=variant,subset=subset,n=len(indices),
                    left_argmax_rate=float(np.mean(actions[indices]==1)),left_probability=float(probabilities[indices,1].mean()),
                    shot_argmax_rate=float(np.mean(actions[indices]==12)),shot_probability=float(probabilities[indices,12].mean()),
                    entropy_mean=float(np.mean(-(probabilities[indices]*np.log(probabilities[indices]+1e-12)).sum(1))),
                    export_matches=export_matches))
    atomic_write_json(OUT/'policy_probe.json',dict(rows=result,note='Same recorded states for every model. Clock/score interventions are synthetic model sensitivity, not match outcomes. Only late production checkpoints retained.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['saved','replay','probe','all'],default='all');args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    atomic_write_json(OUT/'status.json',dict(state='running',phase=args.phase))
    try:
        if args.phase in ('saved','all'): analyze_saved()
        if args.phase in ('replay','all'): replay_and_bank()
        if args.phase in ('probe','all'): probe()
        atomic_write_json(OUT/'status.json',dict(state='completed',phase=args.phase))
    except BaseException as exc:
        atomic_write_json(OUT/'status.json',dict(state='failed',error=repr(exc))); raise


if __name__=='__main__': main()
