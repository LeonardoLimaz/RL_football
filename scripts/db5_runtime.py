"""Frozen arena exports and subprocess collectors for E8 (no training side effects)."""
import hashlib
import json
from pathlib import Path
import shutil
import traceback
import numpy as np
import torch
from core.db5_encoder import encode_raw


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode_team(raw, goalkeeper=False):
    """basic_5 rows of the controlled players; optional AI keeper row for MAPPO.

    The keeper row is critic context only (never acted on). It is encoded from
    the same frame with ``active`` set to the role-0 player. Sticky actions in a
    raw observation belong to the active controlled player, so they are zeroed.
    """
    rows = encode_raw(raw)
    if not goalkeeper:
        return rows
    keeper = dict(raw[0])
    index = np.flatnonzero(np.asarray(keeper['left_team_roles']) == 0)
    if len(index) != 1:
        raise ValueError('Expected exactly one left goalkeeper (role 0)')
    keeper['active'] = int(index[0])
    keeper['sticky_actions'] = np.zeros_like(np.asarray(keeper['sticky_actions']))
    return np.concatenate([rows, encode_raw([keeper])])


def export_policy(model, folder, checkpoint=None):
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    stage = folder.with_name(folder.name + '.writing')
    stage.mkdir(parents=True, exist_ok=False)
    policy = torch.jit.trace(model.cpu().eval(), torch.ones(4, 133))
    torch.jit.save(policy, str(stage / 'policy.pt'))
    shutil.copyfile('core/db5_encoder.py', stage / 'db5_encoder.py')
    shutil.copyfile('core/DB_FOOTBALL_LICENSE.md', stage / 'DB_FOOTBALL_LICENSE.md')
    (stage / 'agent.py').write_text('''from pathlib import Path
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
''', encoding='utf-8')
    (stage / 'manifest.yml').write_text(
        f'team: {folder.name}\ncontrolled_players: 4\ndeterministic: true\n'
        'members: []\ndescription: Shared IPPO with DB-Football basic_5 features and masks\n', encoding='utf-8')
    (stage / 'source.json').write_text(json.dumps(dict(
        checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint) if checkpoint else None,
        upstream='a89b2c230e68e37752be6bb912c39d87796039da',
        encoder_sha256=sha(stage / 'db5_encoder.py'), policy_sha256=sha(stage / 'policy.pt')), indent=2))
    stage.rename(folder)
    return str(folder)


def worker(connection, seed, saved=None, goalkeeper=False, defensive_guidance=False):
    """One engine per process. Restart partial matches on resume, preserving RNG stream.

    ``goalkeeper=True`` (MAPPO critic) appends the AI keeper as a fifth row.
    """
    torch.set_num_threads(1)
    from envs.custom_envs.gfootball import GFootballEnv
    rng = np.random.default_rng(seed)
    episodes = 0
    if saved:
        rng.bit_generator.state = saved['rng']
        episodes = saved['episodes']
    env = None
    pool = None
    current = None
    counters = None
    coach = None
    try:
        def reset():
            nonlocal env, episodes, current, counters, coach
            if defensive_guidance:
                from scripts.defensive_cover import AfterLoss
                coach = AfterLoss()
            choices, probabilities = zip(*pool)
            current = str(rng.choice(choices, p=probabilities))
            if env is None:
                env = GFootballEnv('5_vs_5', rewards='scoring', controlled_players=4, opponent=current)
            else:
                env.set_opponent(current)
            env.reset(seed=int(rng.integers(2**31 - 1)))
            episodes += 1
            counters = dict(steps=0, own_possession=0, advanced_possession=0,
                            owned_pass_requests=0, owned_shot_requests=0, owned_left=0)
            return encode_team(env.raw_observations(), goalkeeper)
        while True:
            command, payload = connection.recv()
            if command == 'init':
                pool = payload
                connection.send(reset())
            elif command == 'pool':
                pool = payload
                connection.send(True)
            elif command == 'state':
                connection.send(dict(rng=rng.bit_generator.state, episodes=episodes,
                                     abandoned_partial_steps=counters['steps']))
            elif command == 'step':
                raw = env.raw_observations()
                labels = coach.targets(raw) if coach is not None else None
                counters['steps'] += 1
                for obs, action in zip(raw, payload):
                    owned = obs['ball_owned_team'] == 0 and obs['ball_owned_player'] == obs['active']
                    if owned:
                        counters['own_possession'] += 1
                        counters['advanced_possession'] += int(obs['ball'][0] >= 0.6 and abs(obs['ball'][1]) <= 0.27)
                        counters['owned_pass_requests'] += int(action in (9, 10, 11))
                        counters['owned_shot_requests'] += int(action == 12)
                        counters['owned_left'] += int(action == 1)
                _, reward, terminated, truncated, _ = env.step(payload)
                done = terminated or truncated
                record = None
                if done:
                    score = [int(v) for v in env.raw_observations()[0]['score']]
                    record = dict(counters, score=score, opponent=current, episode=episodes)
                    features = reset()
                else:
                    features = encode_team(env.raw_observations(), goalkeeper)
                reply = (features, reward * 5.0, done, record)
                connection.send(reply if labels is None else (*reply, labels))
            elif command == 'close':
                break
            else:
                raise ValueError(command)
    except BaseException:
        connection.send({'error': traceback.format_exc()})
    finally:
        if env is not None:
            env.close()
        connection.close()


def evaluate_match(task):
    """Independent full 5v5 game, both sides covered by caller's task list."""
    from arena.agents import make_agent, InProcessAgent
    from arena.match import play_match
    from dataclasses import asdict
    torch.set_num_threads(1)
    candidate, opponent, seed, side = task
    a = InProcessAgent(candidate)
    b = make_agent(opponent, seed=seed + 17) if opponent in ('random', 'builtin') else InProcessAgent(opponent)
    try:
        result = play_match(a, b, seed=seed) if side == 'left' else play_match(b, a, seed=seed)
        record = asdict(result)
        record.update(candidate=candidate, opponent=opponent, candidate_side=side)
        record['goals_for'] = result.goals_left if side == 'left' else result.goals_right
        record['goals_against'] = result.goals_right if side == 'left' else result.goals_left
        if result.forfeit:
            raise RuntimeError(result.summary())
        return record
    finally:
        a.close(); b.close()


def validate_export(model, folder, full_matches=False):
    """Probe uses eager training policy, then arena.check executes isolated export."""
    from arena.probe import ProbeRecorder
    from arena.check import run_check
    from dataclasses import asdict
    from envs.custom_envs.gfootball import GFootballEnv
    from core.file_io import atomic_write_json
    folder = Path(folder)
    model = model.cpu().eval()
    if not (folder / 'probe.pkl').exists():
        recorder = ProbeRecorder(4)
        env = GFootballEnv('5_vs_5', rewards='scoring', controlled_players=4)
        rng = np.random.default_rng(81311)
        try:
            for episode in range(2):
                env.reset(seed=81311 + episode)
                recorder.new_episode()
                for _ in range(300):
                    raw = env.raw_observations()
                    features = encode_raw(raw)
                    with torch.inference_mode():
                        actions = model(torch.from_numpy(features)).argmax(-1).tolist()
                    recorder.add(raw, actions)
                    executed = [int(rng.choice(np.flatnonzero(row[:19]))) for row in features] if rng.random() < .3 else actions
                    _, _, terminated, truncated, _ = env.step(executed)
                    if terminated or truncated:
                        break
        finally:
            env.close()
        recorder.save(folder / 'probe.pkl')
    report = run_check(folder, matches=1 if full_matches else 0)
    atomic_write_json(folder / ('check_full.json' if full_matches else 'check_probe.json'),
        dict(verdict='PASS' if report.passed else 'FAIL', findings=[asdict(f) for f in report.findings], matches=report.matches))
    if not report.passed:
        raise RuntimeError(f'Export failed arena.check: {folder}')
