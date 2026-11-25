"""Export the possession hybrid and validate against the two separate source actors."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import shutil

from arena.agents import InProcessAgent
from arena.check import run_check
from arena.probe import ProbeRecorder, load_probe
from core.file_io import atomic_write_json
from scripts.collect_role_switch import ROOT as SWITCH
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.run_opponent_study import ORIGINAL, HELD_OUT, read


ROOT = Path('runs/possession-hybrid')
HYBRID = ROOT / 'submission'
ATTACK = SWITCH / 'old/submission'
DEFENSE = SWITCH / 'new/submission'
AGENTS = dict(hybrid=HYBRID, attack=ATTACK, defense=DEFENSE, mappo=ORIGINAL)
OPPONENTS = dict(builtin='builtin', template='arena/template', v2=HELD_OUT.as_posix())


def build():
    HYBRID.mkdir(parents=True, exist_ok=True)
    previous = read(SWITCH/'matches/schedule.json')['hashes']
    for src in (ATTACK, DEFENSE):
        if fingerprint(src.as_posix()) != previous[src.as_posix()]:
            raise ValueError(f'Previous policy changed: {src}')
    if sha(ATTACK/'db5_encoder.py') != sha(DEFENSE/'db5_encoder.py'):
        raise ValueError('Mismatched encoders')
    for src, name in [(ATTACK/'policy.pt','attack.pt'), (DEFENSE/'policy.pt','defense.pt'),
                      (ATTACK/'db5_encoder.py','db5_encoder.py'), (ATTACK/'DB_FOOTBALL_LICENSE.md','DB_FOOTBALL_LICENSE.md'),
                      (Path('scripts/possession_hybrid_agent.py'),'agent.py')]:
        shutil.copyfile(src, HYBRID/name)
    (HYBRID/'manifest.yml').write_text('team: hybrid-possession\ncontrolled_players: 4\ndeterministic: true\nmembers: []\ndescription: Frozen attack and defense policies selected by possession\n',encoding='utf-8')
    agents = [InProcessAgent(p) for p in (ATTACK,DEFENSE,HYBRID)]
    recorder = ProbeRecorder(4)
    counters = Counter()
    try:
        for episode in load_probe(ATTACK/'probe.pkl')['episodes']:
            recorder.new_episode()
            for agent in agents:
                agent.reset()
            last_owner = 1
            for step in episode:
                obs = step['obs']
                owner = int(obs[0]['ball_owned_team'])
                if owner >= 0:
                    last_owner = owner
                a,b = (agent.act(obs) for agent in agents[:2])
                expected = a if last_owner == 0 else b
                if agents[2].act(obs) != expected:
                    raise ValueError('Routing disagrees with the separate policies')
                recorder.add(obs,expected)
                counters[f'owner_{owner}_mode_{last_owner}'] += 1
                counters['different_source_actions'] += int(a != b)
    finally:
        for agent in agents:
            agent.close()
    if not all(counters[k] for k in ('owner_0_mode_0','owner_1_mode_1','owner_-1_mode_0',
                                     'owner_-1_mode_1','different_source_actions')):
        raise ValueError(f'Probe lacks required possession cases: {counters}')
    recorder.save(HYBRID/'probe.pkl')
    report = run_check(HYBRID)
    atomic_write_json(HYBRID/'check_full.json',dict(verdict='PASS' if report.passed else 'FAIL',
        findings=[asdict(f) for f in report.findings],matches=report.matches))
    if not report.passed:
        raise RuntimeError('Hybrid did not pass the official arena check')
    atomic_write_json(ROOT/'routing.json',dict(frames=recorder.num_steps,counts=counters,
        attack=ATTACK.as_posix(),defense=DEFENSE.as_posix(),hybrid_hash=fingerprint(HYBRID.as_posix())))


if __name__=='__main__':
    build()
