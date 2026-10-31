"""D7: bounded frozen-policy diagnosis, paired seeds/sides, raw opportunity data."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import torch
import numpy as np
from core.db5_encoder import encode_raw
from core.checkpoint import load_checkpoint
from core.file_io import atomic_write_json
from networks.db5_ippo import DB5Policy
from scripts.db5_runtime import sha

SOURCE = 'runs/e8_db5_seed83/milestones/checkpoint_gs5242880.pt'


def collect(task):
    mode, seed, side, root = task
    torch.set_num_threads(1); torch.manual_seed(seed + 911)
    from arena.match import _make_engine
    model = DB5Policy().eval()
    model.load_state_dict(load_checkpoint(Path(SOURCE))['algorithm']['model'])
    env = _make_engine(4 if side == 'left' else 0, 4 if side == 'right' else 0,
                       seed, '5_vs_5', False, None)
    name = f'{mode}_{side}_{seed}'
    counts = Counter(); sums = Counter(); states = []; events = []; executed_actions = []
    previous_score = [0, 0]; previous_owner = -1
    try:
        raw = env.reset(); done = False; step = 0
        while not done:
            x = torch.from_numpy(encode_raw(raw))
            with torch.inference_mode():
                logits = model(x); probs = logits.softmax(-1)
                unmasked = model.actor(x[:, 19:]).softmax(-1)
                actions = logits.argmax(-1) if mode == 'argmax' else torch.multinomial(probs, 1).squeeze(-1)
            counts.update(map(int, actions))
            first = raw[0]
            owner = int(first['ball_owned_player']) if first['ball_owned_team'] == 0 else -1
            if owner != previous_owner:
                events.append(dict(step=step, kind='owner_change', old=previous_owner, new=owner,
                                   x=float(first['ball'][0]), ball_team=int(first['ball_owned_team'])))
            previous_owner = owner
            for i, obs in enumerate(raw):
                owned = obs['ball_owned_team'] == 0 and obs['active'] == obs['ball_owned_player']
                if not owned:
                    continue
                sums['owned_steps'] += 1
                distance = float(np.linalg.norm(np.array(obs['ball'][:2]) - obs['left_team'][obs['active']]))
                allowed_pass = bool(x[i, 9:12].sum())
                allowed_shot = bool(x[i, 12])
                sums['pass_opportunities'] += allowed_pass
                sums['shot_opportunities'] += allowed_shot
                sums['pass_probability_sum'] += float(probs[i, 9:12].sum())
                sums['shot_probability_sum'] += float(probs[i, 12])
                sums['unmasked_pass_probability_sum'] += float(unmasked[i, 9:12].sum())
                sums['unmasked_shot_probability_sum'] += float(unmasked[i, 12])
                sums['owned_right'] += int(actions[i] == 5)
                sums['owned_pass_commands'] += int(actions[i] in (9, 10, 11))
                sums['owned_shot_commands'] += int(actions[i] == 12)
                sums['advanced_owned_steps'] += int(obs['ball'][0] >= .64 and abs(obs['ball'][1]) <= .27)
                row = dict(step=step, active=int(obs['active']), ball=[float(v) for v in obs['ball']],
                    distance=distance, action=int(actions[i]), pass_allowed=allowed_pass, shot_allowed=allowed_shot,
                    probs=probs[i].tolist(), unmasked_probs=unmasked[i].tolist())
                states.append(row)
            executed_actions.append(actions.tolist())
            raw, _, done, _ = env.step(actions.tolist()); step += 1
            score = [int(v) for v in raw[0]['score']]
            if score != previous_score:
                events.append(dict(step=step, kind='score', before=previous_score, after=score))
                previous_score = score
        physical_score = [int(v) for v in env.unwrapped._env.observation()['score']]
        normalized_score = physical_score if side == 'left' else physical_score[::-1]
        assert score == normalized_score, (score, normalized_score)
        result = dict(id=name, mode=mode, seed=seed, side=side, steps=step, score=score,
                      actions=dict(counts), counters=dict(sums), events=events)
        path = Path(root)
        np.save(path / f'{name}_actions.npy', np.asarray(executed_actions, dtype=np.int16))
        (path / f'{name}_owned.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in states))
        atomic_write_json(path / f'{name}.json', result)
        return result
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out/'plan.json', dict(source=SOURCE, sha256=sha(SOURCE), seeds=[3198300,3198301],
        modes=['argmax','sample'], sides=['left','right'], opponent='builtin', games=8))
    tasks=[(mode, seed, side, str(args.out)) for mode in ('argmax','sample')
           for seed in (3198300,3198301) for side in ('left','right')]
    results=[]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(collect,t) for t in tasks]):
            result=future.result(); results.append(result)
            print(result['id'],result['score'],flush=True)
    summary={}
    for mode in ('argmax','sample'):
        games=[r for r in results if r['mode']==mode]; counts=Counter(); sums=Counter()
        for r in games:
            counts.update(r['actions']); sums.update(r['counters'])
        summary[mode]=dict(games=len(games),goals_for=sum(r['score'][0] for r in games),
            goals_against=sum(r['score'][1] for r in games),actions=dict(counts),counters=dict(sums))
    atomic_write_json(args.out/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
