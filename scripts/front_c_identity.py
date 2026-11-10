"""Identity and deterministic behavioral audit of our DB5 frozen actors."""
from collections import Counter
import hashlib
from pathlib import Path

import torch
from arena.probe import load_probe
from core.db5_encoder import encode_raw
from scripts.db5_runtime import sha


def actor_id(folder):
    model=torch.jit.load(str(Path(folder)/'policy.pt'),map_location='cpu')
    h=hashlib.sha256()
    h.update(sha(Path(folder)/'db5_encoder.py').encode())
    for name,tensor in sorted(model.actor.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def compare_histories(first, second):
    model=torch.jit.load(str(Path(second)/'policy.pt'),map_location='cpu').eval()
    totals=Counter()
    for episode in load_probe(Path(first)/'probe.pkl')['episodes']:
        for frame in episode:
            got=model(torch.from_numpy(encode_raw(frame['obs']))).argmax(-1).tolist()
            for expected,action in zip(frame['actions'],got):
                totals['decisions']+=1
                totals['changed']+=int(expected!=action)
    return dict(decisions=totals['decisions'],different_actions=totals['changed'],
                fraction=totals['changed']/totals['decisions'],
                actor_ids=[actor_id(first),actor_id(second)])
