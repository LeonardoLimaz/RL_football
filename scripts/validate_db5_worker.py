"""Full-match integration check: four-player frozen opponent and worker reset."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from scripts.db5_runtime import worker
from scripts.train_db5 import receive
from core.file_io import atomic_write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--goalkeeper', action='store_true',
                        help='Frente B: worker appends the AI keeper row (MAPPO critic context)')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.manual_seed(817)
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, 817, None, args.goalkeeper))
    process.start(); child.close()
    records = []; reward_sum = 0.0
    policy = torch.jit.load(str(Path(args.snapshot) / 'policy.pt'))
    try:
        parent.send(('init', [(args.snapshot, 1.0)]))
        features = receive(parent)
        for _ in range(3100):
            assert features.shape == ((5, 133) if args.goalkeeper else (4, 133))
            # Four active player roles must exclude the goalkeeper's role 0.
            # Player vector occupies indices 72:91; role onehot is 77:87.
            assert (features[:4, 77] == 0).all()
            if args.goalkeeper:
                assert features[4, 77] == 1 and features[4, 89] == features[4, 90] == 0
            with torch.inference_mode():
                actions = torch.distributions.Categorical(logits=policy(torch.from_numpy(features[:4]))).sample().tolist()
            parent.send(('step', actions))
            features, reward, done, record = receive(parent)
            reward_sum += reward
            if done:
                assert record['steps'] in (3000, 3001)
                assert reward_sum == 5 * (record['score'][0] - record['score'][1])
                records.append(record)
                reward_sum = 0.0
        assert len(records) == 1
        parent.send(('state', None))
        state = receive(parent)
        assert state['episodes'] == 2 and state['abandoned_partial_steps'] > 0
        args.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.out, dict(passed=True, records=records, worker_state=state,
            snapshot=args.snapshot, goalkeeper_row=args.goalkeeper, tested='4v4 control; AI keepers; goal reward; terminal/reset; frozen snapshot inference'))
        print(json.dumps(dict(passed=True, completed_games=len(records), worker_episodes=state['episodes'])))
    finally:
        parent.send(('close', None)); process.join(timeout=10)
        if process.is_alive():
            process.terminate(); process.join(timeout=3)
        parent.close()


if __name__ == '__main__':
    main()
