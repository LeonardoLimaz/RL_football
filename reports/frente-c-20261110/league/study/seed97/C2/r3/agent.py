from pathlib import Path
import torch
from db5_encoder import encode_raw

class Agent:
    def __init__(self, path):
        torch.set_num_threads(1)
        self.model = torch.jit.load(str(Path(path) / 'policy.pt'), map_location='cpu').eval()

    def reset(self):
        pass

    @torch.inference_mode()
    def act(self, observations):
        return self.model(torch.from_numpy(encode_raw(observations))).argmax(-1).tolist()
