"""Export identical actor weights for paired argmax/sampling evaluation (D1)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym
import numpy as np
import torch
import yaml

from arena.probe import load_probe, ProbeRecorder
from core.checkpoint import load_checkpoint
from scripts.export_submission import load_trained_model

AGENT = '''from pathlib import Path
import json
import os
import torch
from gfootball.env.wrappers import Simple115StateWrapper

class Agent:
    def __init__(self, path):
        self.actor = torch.jit.load(str(Path(path) / 'weights/actor.pt'), map_location='cpu').eval()
        self.mode = json.loads((Path(path) / 'selection.json').read_text())['mode']
        self.seed = int(os.environ.get('D1_ACTION_SEED', '0'))
        self.generator = torch.Generator(device='cpu')
        self.reset()

    def reset(self):
        self.generator.manual_seed(self.seed)

    def act(self, observations):
        x = torch.as_tensor(Simple115StateWrapper.convert_observation(observations, True), dtype=torch.float32)
        with torch.no_grad():
            logits = self.actor(x)
            if self.mode == 'argmax':
                return logits.argmax(-1).tolist()
            return torch.multinomial(logits.softmax(-1), 1, generator=self.generator).squeeze(-1).tolist()
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args_cli = parser.parse_args()
    reference = json.loads((args_cli.reference/'weights/source.json').read_text())
    checkpoint = args_cli.run/reference['file']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == reference['sha256']
    args, Network, wrappers = load_trained_model(args_cli.run, checkpoint)
    assert args.network == 'DiscreteActorCritic'
    enhanced = args.env_kwargs.get('features') == 'enhanced139'
    assert not args.env_kwargs.get('action_mask'), 'Use a mask-aware exporter for masked runs'
    model = Network(SimpleNamespace(single_observation_space=gym.spaces.Box(-1,1,(139 if enhanced else 115,)),
                                    single_action_space=gym.spaces.Discrete(19)), **args.network_kwargs).eval()
    model.load_state_dict(load_checkpoint(checkpoint)['algorithm']['agent_state_dict'])
    from gfootball.env.wrappers import Simple115StateWrapper
    if enhanced:
        from core.football_features import encode_observations
        convert = encode_observations
    else:
        convert = lambda observations: Simple115StateWrapper.convert_observation(observations, True)
    probe = load_probe(args_cli.reference/'probe.pkl')
    batch = torch.as_tensor(np.concatenate([convert(s['obs'])
                                            for e in probe['episodes'] for s in e]),dtype=torch.float32)
    expected = torch.tensor([s['actions'][0] for e in probe['episodes'] for s in e])
    with torch.no_grad():
        actor = torch.jit.trace(model.actor, batch[:1])
        torch.testing.assert_close(actor(batch), model.actor(batch), rtol=1e-6, atol=1e-6)
        assert torch.equal(actor(batch).argmax(-1), expected)
        original = torch.jit.load(str(args_cli.reference/'weights/policy.pt'))
        assert torch.equal(original(batch), expected)
    args_cli.out.mkdir(parents=True, exist_ok=False)
    for mode in ('argmax','sampling'):
        folder = args_cli.out/mode
        (folder/'weights').mkdir(parents=True)
        if mode == 'argmax':
            actor.save(str(folder/'weights/actor.pt'))
        else:
            shutil.copyfile(args_cli.out/'argmax/weights/actor.pt',folder/'weights/actor.pt')
        agent_source = AGENT
        if enhanced:
            shutil.copyfile(Path(__file__).resolve().parents[1]/'core/football_features.py', folder/'football_features.py')
            agent_source = agent_source.replace('from gfootball.env.wrappers import Simple115StateWrapper',
                                                'from football_features import encode_observations')
            agent_source = agent_source.replace('Simple115StateWrapper.convert_observation(observations, True)',
                                                'encode_observations(observations)')
        (folder/'agent.py').write_text(agent_source,encoding='utf-8')
        (folder/'selection.json').write_text(json.dumps({'mode':mode}),encoding='utf-8')
        (folder/'weights/source.json').write_text(json.dumps(reference,indent=2),encoding='utf-8')
        shutil.copyfile(args_cli.run/'config.yml',folder/'weights/config.yml')
        (folder/'manifest.yml').write_text(yaml.safe_dump(dict(team=f'{args_cli.out.name}-{mode}',members=[],
                    controlled_players=1,deterministic=mode=='argmax',
                    description='Identical actor weights; selection rule only.')),encoding='utf-8')
        recorder = ProbeRecorder(1)
        for episode in probe['episodes']:
            recorder.new_episode()
            generator = torch.Generator().manual_seed(0)
            for step in episode:
                x=torch.as_tensor(convert(step['obs']),dtype=torch.float32)
                with torch.no_grad():
                    # Reference actions come from the eager actor, not the exported agent.
                    logits=model.actor(x)
                    action=logits.argmax(-1) if mode=='argmax' else torch.multinomial(logits.softmax(-1),1,generator=generator).squeeze(-1)
                recorder.add(step['obs'],action.tolist())
        recorder.save(folder/'probe.pkl')
    hashes = [hashlib.sha256((args_cli.out/m/'weights/actor.pt').read_bytes()).hexdigest()
              for m in ('argmax','sampling')]
    assert hashes[0] == hashes[1]
    # Check the sampling primitive against a known nonuniform distribution.
    probabilities=torch.tensor([[.40,.35,.25]]).expand(50000,-1)
    sampled=torch.multinomial(probabilities,1,generator=torch.Generator().manual_seed(99)).flatten()
    frequency=torch.bincount(sampled,minlength=3).float()/len(sampled)
    assert torch.max(torch.abs(frequency-probabilities[0])) < .01
    validation=dict(reference_checkpoint=reference,actor_sha256=hashes[0],
                    reference_probe_actions=len(expected),argmax_matches_reference=True,
                    eager_vs_traced_logits=True,sampler_frequency=frequency.tolist(),
                    sampler_expected=[.4,.35,.25],sampling_temperature=1)
    (args_cli.out/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(json.dumps(validation,indent=2))


if __name__ == '__main__':
    main()
