"""One-time audited operational migration for the interrupted E9 export.

Preserves the original checkpoint and checks all payloads except source hashes
for equality. Run only after the container has stopped.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import zipfile
import numpy as np
import torch
import yaml
from core.checkpoint import load_checkpoint
from core.file_io import atomic_write_json, replace_with_retry
from scripts.db5_runtime import sha


def equal(a,b):
    if isinstance(a,torch.Tensor): return torch.equal(a,b)
    if isinstance(a,np.ndarray): return np.array_equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def main():
    root=Path('runs/experiments/e9_db5_seed97'); run=root/'control'
    trainer='scripts/train_db5_attack.py'; helper='scripts/db5_export_io.py'
    with zipfile.ZipFile('logs/source-e9-status-recovery-20261031.zip') as z:
        old=z.read(trainer).decode().replace('\r\n','\n')
    expected=old.replace('from scripts.db5_runtime import export_policy, validate_export, sha',
        'from scripts.db5_runtime import validate_export, sha\nfrom scripts.db5_export_io import export_policy')
    expected=expected.replace("    files = ['scripts/train_db5_attack.py', 'scripts/db5_attack_runtime.py', 'core/db5_attack_reward.py',",
        "    files = ['scripts/train_db5_attack.py', 'scripts/db5_attack_runtime.py', 'core/db5_attack_reward.py',\n             'scripts/db5_export_io.py',")
    expected=expected.replace('                if not folder.exists():\n                    export_policy(deepcopy(model), folder, run / \'milestones\' / checkpoint.name)',
        '                export_policy(deepcopy(model), folder, run / \'milestones\' / checkpoint.name)')
    assert Path(trainer).read_text()==expected, 'Unexpected learning-code change'
    cfg_path=run/'config.yml'; cfg=yaml.safe_load(cfg_path.read_text())
    plan=json.loads((root/'plan.json').read_text())
    for file,digest in cfg['source_sha256'].items():
        if file!=trainer: assert sha(file)==digest,file
    for file,digest in plan['source_hashes'].items():
        if file!=trainer: assert sha(file)==digest,file
    assert cfg['source_sha256'][trainer]==plan['source_hashes'][trainer]
    checkpoint=run/'checkpoint_gs1572864.pt'
    original=load_checkpoint(checkpoint)
    assert original['global_step']==1572864 and original['algorithm']['config']==cfg
    backup=root/'recovery_export_io_20261031'; backup.mkdir(exist_ok=False)
    for file,name in [(checkpoint,checkpoint.name),(cfg_path,'config.yml'),(root/'plan.json','plan.json'),
                      (run/'status.json','control_status.json'),(root/'experiment_status.json','experiment_status.json')]:
        shutil.copyfile(file,backup/name)
    old_checkpoint_hash=sha(checkpoint)
    old_trainer_hash=cfg['source_sha256'][trainer]
    cfg['source_sha256'][trainer]=sha(trainer); cfg['source_sha256'][helper]=sha(helper)
    repaired=deepcopy(original); repaired['algorithm']['config']=cfg
    temporary=checkpoint.with_suffix('.repaired.tmp')
    with temporary.open('wb') as stream:
        torch.save(repaired,stream); stream.flush(); os.fsync(stream.fileno())
    verified=load_checkpoint(temporary)
    verified['algorithm']['config']=original['algorithm']['config']
    assert equal(original,verified), 'Checkpoint payload changed beyond provenance'
    replace_with_retry(temporary,checkpoint)
    cfg_temporary=cfg_path.with_suffix('.repair.tmp')
    cfg_temporary.write_text(yaml.safe_dump(cfg,sort_keys=False))
    replace_with_retry(cfg_temporary,cfg_path)
    plan['source_hashes'][trainer]=sha(trainer)
    atomic_write_json(root/'plan.json',plan)
    record=dict(at=datetime.now(timezone.utc).isoformat(),step=1572864,
        reason='Operational export repair: avoid directory rename on Windows bind mount',
        old_trainer_sha256=old_trainer_hash,new_trainer_sha256=sha(trainer),helper_sha256=sha(helper),
        checkpoint_original_sha256=old_checkpoint_hash,checkpoint_repaired_sha256=sha(checkpoint),
        changed_checkpoint_fields=['algorithm.config.source_sha256'],
        model_optimizer_popart_rng_counters_and_other_state_exact=True,
        original_checkpoint=str(backup/checkpoint.name),permanent_milestone_untouched=True)
    atomic_write_json(backup/'repair.json',record)
    print(json.dumps(record,indent=2))


if __name__=='__main__': main()
