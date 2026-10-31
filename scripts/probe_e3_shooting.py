"""Supplement D2: retain every possession frame of the short easy-goal drill."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import gymnasium as gym
import envs.custom_envs
from scripts.diagnose_e3_transfer import model_from_checkpoint
from core.file_io import atomic_write_json

torch.set_num_threads(1)
root = Path('results/d2_e3_transfer')
plan = json.loads((root/'plan.json').read_text())
model = model_from_checkpoint(plan['models']['curriculum_1']['checkpoint'])
env = gym.make('GFootball/academy_empty_goal_close-v0',rewards='scoring',opponent='builtin')
observations, seeds = [], []
try:
    for i in range(plan['episodes']):
        seed = plan['seed_start']+i
        obs,_ = env.reset(seed=seed)
        done = False
        while not done:
            raw = env.unwrapped.raw_observations()[0]
            if raw['ball_owned_team'] == 0 and raw['ball_owned_player'] == raw['active']:
                observations.append(obs.copy()); seeds.append(seed)
            with torch.inference_mode():
                action = int(model.act(torch.from_numpy(obs)[None],deterministic=True)[0])
            obs,_,term,trunc,_ = env.step(action)
            done = term or trunc
finally:
    env.close()
bank = np.stack(observations)
np.savez_compressed(root/'close_possession_bank.npz',observations=bank,seeds=seeds)
rows = []
for label,entry in plan['models'].items():
    model = model_from_checkpoint(entry['checkpoint'])
    with torch.inference_mode():
        logits = model.actor(torch.from_numpy(bank))
        prob = logits.softmax(-1)
    rows.append(dict(model=label,observations=len(bank),shot_probability=float(prob[:,12].mean()),
                     shot_argmax_rate=float((logits.argmax(-1) == 12).float().mean()),
                     pass_probability=float(prob[:,9:12].sum(-1).mean())))
atomic_write_json(root/'close_possession_probe.json',dict(source='curriculum_1',
    scenario='academy_empty_goal_close',sampling='every pre-action possession frame, same seeds as D2',rows=rows))
print(json.dumps(rows,indent=2))
