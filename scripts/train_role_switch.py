"""Paired supervised fine-tuning of the frozen MAPPO actor. No rules at inference."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from core.checkpoint import latest_checkpoint_path, load_checkpoint, save_checkpoint
from core.file_io import atomic_write_json
from networks.db5_mappo import DB5MAPPOPolicy
from scripts.collect_role_switch import ROOT, SOURCE, BASE
from scripts.db5_export_io import export_policy
from scripts.db5_runtime import sha, validate_export


def load_split(seeds, sides, device):
    chunks={key:[] for key in ('x','anchors','old','new')}
    for seed in seeds:
        for side in sides:
            with np.load(ROOT/'data'/f'{seed}-{side}.npz') as f:
                for k in chunks:
                    chunks[k].append(f[k])
    return {k:torch.from_numpy(np.concatenate(items)).to(device) for k,items in chunks.items()}


def train(preserve_possession=False):
    spec=json.loads((ROOT/'data/plan.json').read_text())
    assert (ROOT/'data/complete.json').is_file()
    device=torch.device('cuda')
    parent=SOURCE/'milestones/checkpoint_gs393216.pt'
    if sha(parent)!=json.loads((Path(BASE)/'source.json').read_text())['checkpoint_sha256']:
        raise ValueError('Parent checkpoint mismatch')
    original=DB5MAPPOPolicy().to(device)
    original.load_state_dict(load_checkpoint(parent)['algorithm']['model'])
    trainset=load_split(spec['train'],spec['sides'],device)
    val=load_split(spec['validation'],spec['sides'],device)
    if not len(val['x']) or not (trainset['old']!=trainset['new']).any():
        raise ValueError('Insufficient paired role-switch examples')
    with torch.no_grad():
        reference=original(trainset['anchors']).softmax(-1)
        val_reference=original(val['anchors']).argmax(-1)
    output=ROOT
    if preserve_possession:
        output=Path('runs/possession-study/seed167')
        teacher=ROOT/'old/submission/policy.pt'
        from scripts.evaluate_population import fingerprint
        previous=json.loads((ROOT/'matches/schedule.json').read_text())
        for name in ('old','new'):
            path=previous['arms'][name]
            if fingerprint(path)!=previous['hashes'][path]:
                raise ValueError(f'Previous study policy changed: {name}')
        with torch.no_grad():
            attacking=torch.jit.load(str(teacher),map_location=device).eval()
            attack_reference=attacking(trainset['anchors']).softmax(-1)
        output.mkdir(parents=True,exist_ok=True)
        protocol=dict(parent=sha(parent),teacher=sha(teacher),own_team_column=36,extra_kl=4.,
                      data={p.name:sha(p) for p in sorted((ROOT/'data').glob('*.npz'))})
        manifest=output/'protocol.json'
        if manifest.exists() and json.loads(manifest.read_text())!=protocol:
            raise ValueError('Possession experiment inputs changed')
        atomic_write_json(manifest,protocol)
    for arm in (('new',) if preserve_possession else ('old','new')):
        run=output/arm
        run.mkdir(parents=True,exist_ok=True)
        model=deepcopy(original)
        opt=torch.optim.Adam(model.actor.parameters(),lr=.0001)
        last=latest_checkpoint_path(run)
        history=[]
        if last:
            state=load_checkpoint(last)['algorithm']
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            history=state['history']
        for epoch in range(len(history),16):
            rng=torch.Generator(device=device).manual_seed(16700+epoch)
            perm=torch.randperm(len(trainset['x']),device=device,generator=rng)
            for batch in perm.split(256):
                anchor=torch.randint(len(reference),(len(batch),),device=device,generator=rng)
                imitation=F.cross_entropy(model(trainset['x'][batch]),trainset[arm][batch])
                anchor_obs=trainset['anchors'][anchor]
                log_policy=model(anchor_obs).log_softmax(-1)
                preserve=F.kl_div(log_policy,reference[anchor],reduction='batchmean')
                if preserve_possession:
                    # basic_5: 19 availability bits followed by the 18 ball features.
                    # The last ball feature is team ownership, shared by all four rows.
                    owned=anchor_obs[:,36]>.5
                    owned_loss=F.kl_div(log_policy,attack_reference[anchor],reduction='none').sum(-1)
                    preserve=preserve+protocol['extra_kl']*(owned_loss*owned).sum()/owned.sum().clamp_min(1)
                opt.zero_grad()
                (imitation+preserve).backward()
                torch.nn.utils.clip_grad_norm_(model.actor.parameters(),.5,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                pred=model(val['x']).argmax(-1)
                changed=val['old']!=val['new']
                history.append(dict(epoch=epoch+1,validation_accuracy=(pred==val[arm]).float().mean().item(),
                    changed_accuracy=(pred[changed]==val[arm][changed]).float().mean().item(),
                    preserved_actions=(model(val['anchors']).argmax(-1)==val_reference).float().mean().item()))
            last=save_checkpoint(run,epoch+1,dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history),checkpoints_to_keep=2)
            atomic_write_json(run/'history.json',history)
        actor=model.export_module()
        export_policy(deepcopy(actor),run/'submission',last)
        validate_export(deepcopy(actor),run/'submission',full_matches=True)
        print(arm,history[-1],flush=True)
    atomic_write_json(output/'training.json',dict(train_labels=len(trainset['x']),validation_labels=len(val['x']),
        changed_train=int((trainset['old']!=trainset['new']).sum()),changed_validation=int((val['old']!=val['new']).sum()),
        device=torch.cuda.get_device_name(),epochs=16,parent_sha256=sha(parent)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preserve-possession',action='store_true')
    train(parser.parse_args().preserve_possession)
