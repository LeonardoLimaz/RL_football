"""Tournament entry point for the frozen attack actor with the learned selector."""
import json
from pathlib import Path
import torch
from db5_encoder import encode_raw
from pass_geometry import lane
from pass_selector_runtime import FirstOpportunity,Predictor


class Agent:
    def __init__(self,path):
        torch.set_num_threads(1)
        folder=Path(path)
        self.actor=torch.jit.load(str(folder/'policy.pt'),map_location='cpu').eval()
        self.selector=Predictor(json.loads((folder/'selector.json').read_text(encoding='utf8')))
        self.gate=FirstOpportunity()

    def reset(self):
        self.gate.reset()

    @torch.inference_mode()
    def act(self,observations):
        x=encode_raw(observations)
        actions=self.actor(torch.from_numpy(x)).argmax(-1).tolist()
        offer=self.gate.get(observations,actions,x,lane)
        if offer is not None:
            slot,_,action,features=offer
            if self.selector.probability(features)>=self.selector.threshold:
                actions[slot]=action
        return actions
