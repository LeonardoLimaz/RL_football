"""Bundle the selector, test it against the training network and run the official checker."""
from dataclasses import asdict
import inspect
from pathlib import Path
import shutil

import torch
from torch import nn
from arena.agents import InProcessAgent
from arena.check import run_check
from arena.match import _make_engine
from arena.probe import ProbeRecorder
from core.checkpoint import latest_checkpoint_path,load_checkpoint
from core.db5_encoder import encode_raw
from core.file_io import atomic_write_json
from scripts.collect_pass_selector import AGENT,OPP,ROOT,REPORT,SUB
from scripts.db5_runtime import sha
from scripts.investigate_pressure_pass import lane,MIN_GAIN,LANE,OPEN,PRESSURE
from scripts.pass_selector_runtime import FirstOpportunity
from scripts.run_opponent_study import read


@torch.inference_mode()
def record():
    torch.set_num_threads(1)
    weights=read(SUB/'selector.json')
    mean,scale=[torch.tensor(weights[k],dtype=torch.float32) for k in ('mean','scale')]
    eager=nn.Sequential(nn.Linear(len(mean),16),nn.Tanh(),nn.Linear(16,1))
    eager.load_state_dict(load_checkpoint(latest_checkpoint_path(ROOT/'training'))['algorithm']['model'])
    eager.eval()
    actor=torch.jit.load(str(AGENT/'policy.pt')).eval()
    recorder=ProbeRecorder(4)
    def reference(raw,gate):
        features=encode_raw(raw)
        actions=actor(torch.from_numpy(features)).argmax(-1).tolist()
        offer=gate.get(raw,actions,features,lane)
        selected=None
        if offer is not None:
            slot,_,action,x=offer
            p=float(torch.sigmoid(eager(((torch.from_numpy(x)-mean)/scale).clamp(-6,6))))
            selected=int(p>=weights['threshold'])
            if selected:
                actions[slot]=action
        return actions,selected
    counts={0:0,1:0}
    sequence_steps=0
    for i in range(12):
        left=i%2==0
        other=InProcessAgent(OPP['template'])
        nl,nr=(4,other.controlled_players) if left else (other.controlled_players,4)
        env=_make_engine(nl,nr,18150000+i,'5_vs_5',False,None)
        try:
            raw=env.reset()
            other.reset()
            gate=FirstOpportunity()
            if i<2:
                recorder.new_episode()
            for step in range(3001):
                ours,theirs=(raw[:nl],raw[nl:]) if left else (raw[nl:],raw[:nl])
                actions,selected=reference(ours,gate)
                warm=i<2 and step<96
                if warm:
                    recorder.add(ours,actions)
                    sequence_steps+=1
                capture=not warm and selected is not None and counts[selected]<10
                if capture:
                    recorder.new_episode()
                    recorder.add(ours,actions)
                    counts[selected]+=1
                opponent_actions=other.act(theirs)
                raw,_,done,_=env.step(actions+opponent_actions if left else opponent_actions+actions)
                if capture and not done:
                    # Replay the step immediately after a real decision with its used flag.
                    following=raw[:nl] if left else raw[nl:]
                    next_gate=FirstOpportunity()
                    next_gate.used,next_gate.score=gate.used,gate.score
                    recorder.add(following,reference(following,next_gate)[0])
                if done or (min(counts.values())>=6 and step>=95):
                    break
        finally:
            env.close()
            other.close()
        if i>=1 and min(counts.values())>=6:
            break
    if min(counts.values())<1:
        raise ValueError(f'Probe missed a branch: {counts}')
    recorder.save(SUB/'probe.pkl')
    return dict(accepted_episodes=counts[1],rejected_episodes=counts[0],continuous_steps=sequence_steps,
                recorded_steps=recorder.num_steps)


def main():
    SUB.mkdir(parents=True,exist_ok=True)
    for name in ('policy.pt','db5_encoder.py','DB_FOOTBALL_LICENSE.md'):
        shutil.copyfile(AGENT/name,SUB/name)
    shutil.copyfile('scripts/selected_pass_agent.py',SUB/'agent.py')
    shutil.copyfile('scripts/pass_selector_runtime.py',SUB/'pass_selector_runtime.py')
    shutil.copyfile(ROOT/'training/selector.json',SUB/'selector.json')
    geometry='import numpy as np\n\n'+f'PRESSURE={PRESSURE!r}\nOPEN={OPEN!r}\nMIN_GAIN={MIN_GAIN!r}\nLANE={LANE!r}\n\n'
    (SUB/'pass_geometry.py').write_text(geometry+inspect.getsource(lane),encoding='utf8')
    (SUB/'manifest.yml').write_text('team: ataque-seletor-passe\ncontrolled_players: 4\ndeterministic: true\nmembers: []\n')
    coverage=record()
    report=run_check(SUB)
    data=dict(verdict='PASS' if report.passed else 'FAIL',probe=coverage,
              findings=[asdict(v) for v in report.findings],matches=report.matches,actor_sha256=sha(SUB/'policy.pt'))
    atomic_write_json(SUB/'check_full.json',data)
    atomic_write_json(REPORT/'check_full.json',data)
    if not report.passed or not any(f.check=='probe' and '100.0%' in f.message for f in report.findings):
        raise RuntimeError('Submission did not pass exact probe and official checker')
    dest=REPORT/'submission'
    dest.mkdir(exist_ok=True)
    for p in SUB.iterdir():
        if p.is_file():
            shutil.copyfile(p,dest/p.name)


if __name__=='__main__':
    main()
