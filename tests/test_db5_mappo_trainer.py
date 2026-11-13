"""Frente B trainer plumbing without the football engine: a fake worker speaks the
db5_runtime pipe protocol, so rollout -> GAE -> PPO -> checkpoint -> pause/resume
runs end to end for both critics. GRF/arena behavior is validated in Docker."""
from argparse import Namespace
from pathlib import Path
import json
import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
EPISODE = 7


def fake_worker(connection, seed, saved=None, goalkeeper=False):
    rng = np.random.default_rng(seed)
    episodes = saved['episodes'] if saved else 0
    if saved:
        rng.bit_generator.state = saved['rng']
    steps = 0

    def observe():
        x = rng.normal(size=(4 + int(goalkeeper), 133)).astype(np.float32)
        x[:, :19] = (rng.random((len(x), 19)) > 0.3)
        x[:, 0] = 1
        return x

    while True:
        command, payload = connection.recv()
        if command == 'init':
            episodes += 1
            connection.send(observe())
        elif command == 'pool':
            connection.send(True)
        elif command == 'state':
            connection.send(dict(rng=rng.bit_generator.state, episodes=episodes, abandoned_partial_steps=steps))
        elif command == 'step':
            assert len(payload) == 4
            steps += 1
            done = steps == EPISODE
            record = None
            if done:
                record = dict(score=[1, 0], own_possession=2, advanced_possession=1,
                              owned_pass_requests=0, owned_shot_requests=0, episode=episodes)
                steps = 0; episodes += 1
            connection.send((observe(), 5.0 if done else 0.0, done, record))
        elif command == 'close':
            connection.close()
            return


def fake_validate(model, folder):
    from networks.db5_mappo import DB5MAPPOPolicy
    jit = torch.jit.load(str(Path(folder) / 'policy.pt'))
    if isinstance(model, DB5MAPPOPolicy):  # IPPO keeps the unchanged E8 export
        assert all(name.startswith('actor.') for name, _ in jit.named_parameters())
    x = torch.ones(4, 133)
    torch.testing.assert_close(jit(x), model.cpu()(x))
    (Path(folder) / 'check_probe.json').write_text('{"verdict": "PASS"}')


def fake_gate(run, candidate, previous, cfg, step, status, final=False):
    return dict(builtin=dict(games=4, wins=0, draws=4, goals_for=0, goals_against=0))


def args(run, critic, pause):
    return Namespace(run=run, seed=3, steps=10**6, workers=2, rollout=8, eval_every=10**6,
                     eval_seeds=1, final_eval_seeds=1, checkpoint_every=10**6, device='cpu',
                     pause_after_updates=pause, critic=critic, critic_goalkeeper=critic == 'mappo')


@pytest.fixture
def trainer(monkeypatch):
    import scripts.train_db5 as module
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(module, 'worker', fake_worker)
    monkeypatch.setattr(module, 'validate_export', fake_validate)
    monkeypatch.setattr(module, 'gate', fake_gate)
    yield module
    import signal
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


@pytest.mark.parametrize('critic', ['mappo', 'ippo'])
def test_trainer_runs_pauses_and_resumes(trainer, tmp_path, critic):
    from core.checkpoint import latest_checkpoint_path, load_checkpoint
    run = tmp_path / critic
    trainer.train(args(run, critic, 2))
    status = json.loads((run / 'status.json').read_text())
    assert status['state'] == 'paused' and status['global_step'] == 2 * 2 * 8
    first = load_checkpoint(latest_checkpoint_path(run))['algorithm']
    width = first['model']['critic.0.weight'].shape[0]
    assert width == (570 if critic == 'mappo' else 114)
    assert first['config']['critic'] == critic and first['updates'] == 2
    assert (run / 'snapshots' / 'gs0' / 'policy.pt').exists()

    trainer.train(args(run, critic, 4))
    status = json.loads((run / 'status.json').read_text())
    assert status['state'] == 'paused' and status['global_step'] == 4 * 2 * 8
    second = load_checkpoint(latest_checkpoint_path(run))['algorithm']
    assert second['updates'] == 4 and second['workers'][0]['episodes'] > first['workers'][0]['episodes']
    assert not torch.equal(second['model']['value_std'], torch.ones(()))  # PopArt moved and persisted
    lines = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    assert [m['global_step'] for m in lines] == [16, 32, 48, 64]
    assert all(np.isfinite(m['losses/explained_variance']) for m in lines)

    other = 'ippo' if critic == 'mappo' else 'mappo'
    with pytest.raises(ValueError, match='configuration'):
        trainer.train(args(run, other, 6))  # the two arms never share a run or weights
