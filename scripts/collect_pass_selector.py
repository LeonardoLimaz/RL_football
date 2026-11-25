"""New counterfactual trajectories, split by complete match seed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from pathlib import Path

import torch
from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.db5_encoder import encode_raw
from core.file_io import atomic_write_json
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.investigate_pressure_pass import AGENT,WINDOW,frame,lane,outcome,signature
from scripts.pass_selector_runtime import FirstOpportunity
from scripts.run_opponent_study import HELD_OUT,read

ROOT=Path('runs/pass-selector')
REPORT=Path('reports/seletor-passe')
SUB=ROOT/'submission'
OPP={'template':'arena/template','v2':HELD_OUT.as_posix()}
SPLITS={'train':list(range(17900000,17900024)), 'validation':list(range(18000000,18000008)),
        'local_test':list(range(18100000,18100012))}
SIDES=('left','right')


@torch.inference_mode()
def collect(task):
    split,seed,side,opp=task
    dest=ROOT/'data'/split/f'{seed}-{side}-{opp}.json'
    if dest.is_file():
        return
    torch.set_num_threads(1)
    a,b=InProcessAgent(AGENT),InProcessAgent(OPP[opp])
    left=side=='left'
    nl,nr=(a.controlled_players,b.controlled_players) if left else (b.controlled_players,a.controlled_players)
    actor=torch.jit.load(str(AGENT/'policy.pt')).eval()
    def partition(raw):
        return (raw[:nl],raw[nl:]) if left else (raw[nl:],raw[:nl])
    def decide(raw):
        ours,theirs=partition(raw)
        x=encode_raw(ours)
        return ours,actor(torch.from_numpy(x)).argmax(-1).tolist(),b.act(theirs),x
    def advance(env,actions,other):
        raw,_,done,_=env.step(actions+other if left else other+actions)
        return raw,done
    env=_make_engine(nl,nr,seed,'5_vs_5',False,None)
    replay=None
    pending, hashes, frames, cases=[],[],[],[]
    gate=FirstOpportunity()
    try:
        raw=env.reset()
        b.reset()
        frames.append(frame(partition(raw)[0][0]))
        done=False
        while not done:
            ours,actions,other,x=decide(raw)
            offer=gate.get(ours,actions,x,lane)
            if offer is not None:
                slot,target,action,features=offer
                pending.append((len(hashes),env.get_state(),raw,slot,target,action,features.tolist()))
            raw,done=advance(env,actions,other)
            hashes.append(signature(raw))
            frames.append(frame(partition(raw)[0][0]))
        replay=_make_engine(nl,nr,seed,'5_vs_5',False,None)
        replay.reset()
        for step,state,raw0,slot,target,action,features in pending:
            result={}
            verified=True
            for variant in ('original','pass'):
                replay.set_state(state)
                b.reset()  # Both collection opponents are stateless.
                raw=raw0
                after=[]
                for t in range(WINDOW):
                    _,actions,other,_=decide(raw)
                    if variant=='pass' and t==0:
                        actions[slot]=action
                    raw,done=advance(replay,actions,other)
                    if variant=='original' and signature(raw)!=hashes[step+t]:
                        verified=False
                    after.append(frame(partition(raw)[0][0]))
                    if done:
                        break
                if len(after)!=WINDOW:
                    verified=False
                result[variant]=outcome(frames[step],after,target)
            if verified and result['original']!=outcome(frames[step],frames[step+1:step+1+WINDOW],target):
                raise ValueError('Verified replay disagrees with recorded outcome')
            cases.append(dict(step=step,verified=verified,features=features,action=action,**result))
        atomic_write_json(dest,dict(split=split,seed=seed,side=side,opponent=opp,steps=len(hashes),cases=cases))
    finally:
        env.close()
        if replay is not None:
            replay.close()
        a.close()
        b.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    for split in SPLITS:
        (ROOT/'data'/split).mkdir(parents=True,exist_ok=True)
    plan=dict(splits=SPLITS,sides=list(SIDES),opponents={k:fingerprint(v) for k,v in OPP.items()},
        actor=fingerprint(AGENT.as_posix()),gfootball=version('gfootball'),window=WINDOW,
        code={f:sha(f) for f in ('scripts/collect_pass_selector.py','scripts/pass_selector_runtime.py',
                                 'scripts/investigate_pressure_pass.py','core/db5_encoder.py')})
    marker=ROOT/'data/protocol.json'
    if marker.exists() and read(marker)!=plan:
        raise ValueError('Collection changed since cached matches')
    atomic_write_json(marker,plan)
    tasks=[(split,s,side,o) for split,seeds in SPLITS.items() for s,side,o in product(seeds,SIDES,OPP)]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(collect,tasks),1):
            if i%16==0:
                print(f'{i}/{len(tasks)}',flush=True)


if __name__=='__main__':
    main()
