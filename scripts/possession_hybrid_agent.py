"""Standalone tournament agent; this file is copied into the exported submission."""
from pathlib import Path

import torch
from db5_encoder import encode_raw


class Agent:
    def __init__(self, path):
        torch.set_num_threads(1)
        root = Path(path)
        self.attack = torch.jit.load(str(root / 'attack.pt'), map_location='cpu').eval()
        self.defense = torch.jit.load(str(root / 'defense.pt'), map_location='cpu').eval()
        self.reset()

    def reset(self):
        self.in_attack = False

    @torch.inference_mode()
    def act(self, observations):
        owner = observations[0]['ball_owned_team']
        if owner != -1:
            self.in_attack = owner == 0
        policy = self.attack if self.in_attack else self.defense
        return policy(torch.from_numpy(encode_raw(observations))).argmax(-1).tolist()
