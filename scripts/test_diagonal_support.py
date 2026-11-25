"""Paired evaluation of a single off-ball support runner with the carrier frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import shutil

import numpy as np
import torch

from arena.agents import InProcessAgent
from arena.match import _make_engine
from core.file_io import atomic_write_json
from scripts.db5_runtime import sha
from scripts.evaluate_population import fingerprint
from scripts.investigate_pressure_pass import AGENT, lane
from scripts.run_opponent_study import HELD_OUT, read
from scripts.scripted_e10 import SHOOT_X, SUPPORT_AHEAD, SUPPORT_SIDE, SUPPORT_MAX_X, MIN_GAIN, direction
from scripts.summarize_pressure_pass import write_table

ROOT = Path('runs/diagonal-support')
REPORT = Path('reports/apoio-diagonal')
SEEDS = list(range(17700000,17700012))
OPPONENTS = {'template':'arena/template', 'v2':HELD_OUT.as_posix()}
ARMS = ('original','support')


class Runner:
    """Keep the same teammate and diagonal flank while the same carrier advances."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.carrier = self.player = self.flank = None

    def command(self, raw, slot):
        obs = raw[slot]
        owner = int(obs['active'])
        team = np.asarray(obs['left_team'])
        origin = team[owner]
        opponents = np.asarray(obs['right_team'])[np.asarray(obs['right_team_active'],dtype=bool)]
        slots = {int(o['active']):i for i,o in enumerate(raw) if o['active'] != owner
                 and o['left_team_roles'][o['active']] != 0 and o['left_team_active'][o['active']]}
        if not slots:
            return None
        x = min(origin[0] + SUPPORT_AHEAD, SUPPORT_MAX_X)
        if len(opponents)>=2:
            offside = max(0.,obs['ball'][0],np.sort(opponents[:,0])[-2])
            x = min(x,offside-.01)
        if x < origin[0] + MIN_GAIN:
            return None
        targets = {s:np.array([x,np.clip(origin[1]+s*SUPPORT_SIDE,-.40,.40)]) for s in (-1,1)}
        if owner != self.carrier or self.player not in slots:
            def cost(choice):
                player,flank = choice
                target = targets[flank]
                space = np.linalg.norm(opponents-target,axis=1).min() if len(opponents) else 1.
                return np.linalg.norm(team[player]-target) + max(0.,.10-space) + max(0.,.10-abs(target[1]-origin[1]))
            self.player,self.flank = min(product(sorted(slots),targets),key=cost)
            self.carrier = owner
        i = slots[self.player]
        delta = targets[self.flank]-team[self.player]
        if np.linalg.norm(delta)<.018:
            return i, 14 if any(raw[i]['sticky_actions'][:8]) else 0
        return i,direction(delta)


def play(task):
    seed,side,opp,arm = task
    path = ROOT/f'{seed}-{side}-{opp}-{arm}.json'
    if path.exists():
        return read(path)
    torch.set_num_threads(1)
    a,b = InProcessAgent(AGENT),InProcessAgent(OPPONENTS[opp])
    left = side=='left'
    nl,nr = (a.controlled_players,b.controlled_players) if left else (b.controlled_players,a.controlled_players)
    env = _make_engine(nl,nr,seed,'5_vs_5',False,None)
    runner = Runner()
    counts = dict(possessions=0,pressured=0,forward=0,pressure_frames=0,forward_frames=0,
                  changed_off_ball=0,carrier_changes=0,owned_passes=0)
    try:
        raw = env.reset()
        a.reset()
        b.reset()
        in_possession = saw_pressure = saw_forward = False
        prev_score = None
        done = False
        step = 0
        while not done:
            ours,theirs = (raw[:nl],raw[nl:]) if left else (raw[nl:],raw[:nl])
            obs = ours[0]
            score = tuple(obs['score'])
            if obs['game_mode']!=0 or obs['ball_owned_team']==1 or score!=prev_score:
                in_possession = saw_pressure = saw_forward = False
                runner.reset()
            prev_score = score
            original = a.act(ours)
            actions = list(original)
            slot = next((i for i,o in enumerate(ours) if o['ball_owned_team']==0 and o['ball_owned_player']==o['active']),None)
            if slot is not None and obs['game_mode']==0:
                if not in_possession:
                    counts['possessions'] += 1
                    in_possession = True
                if obs['ball'][0] < SHOOT_X:
                    pressure,_,forward = lane(ours[slot])
                    counts['pressure_frames'] += int(pressure)
                    counts['forward_frames'] += int(forward)
                    counts['pressured'] += int(pressure and not saw_pressure)
                    counts['forward'] += int(forward and not saw_forward)
                    saw_pressure |= pressure
                    saw_forward |= forward
                    if arm=='support':
                        choice = runner.command(ours,slot)
                        if choice is not None:
                            i,action = choice
                            if i==slot:
                                raise ValueError('Support runner is the carrier')
                            actions[i] = action
            if slot is not None:
                counts['owned_passes'] += int(actions[slot] in (9,10,11))
                counts['carrier_changes'] += int(actions[slot]!=original[slot])
            counts['changed_off_ball'] += sum(u!=v for u,v in zip(actions,original))
            other = b.act(theirs)
            raw,_,done,_ = env.step(actions+other if left else other+actions)
            step += 1
        post = raw[0 if left else nl]
        gf,ga = map(int,post['score'])
        if counts['carrier_changes'] or not (0<=counts['forward']<=counts['pressured']<=counts['possessions']):
            raise ValueError('Invalid intervention or possession counts')
        row = dict(seed=seed,side=side,opponent=opp,arm=arm,steps=step,gf=gf,ga=ga,
                   score=float(gf>ga)+.5*(gf==ga),**counts)
        atomic_write_json(path,row)
        return row
    finally:
        env.close()
        a.close()
        b.close()


def summarize(rows):
    indices = np.random.default_rng(177).integers(len(SEEDS),size=(20000,len(SEEDS)))
    totals,paired = {},{}
    for opp in OPPONENTS:
        totals[opp], paired[opp] = {},{}
        groups = {}
        for arm in ARMS:
            games = [r for r in rows if r['opponent']==opp and r['arm']==arm]
            if len(games)!=2*len(SEEDS) or any(g['steps']!=3001 for g in games):
                raise ValueError('Incomplete match set')
            groups[arm] = games
            total = {k:sum(g[k] for g in games) for k in ('gf','ga','possessions','pressured','forward',
                       'forward_frames','pressure_frames','changed_off_ball','carrier_changes','owned_passes')}
            total.update(wins=sum(g['score']==1 for g in games),draws=sum(g['score']==.5 for g in games),
                         losses=sum(g['score']==0 for g in games),score=np.mean([g['score'] for g in games]),
                         forward_rate=total['forward']/total['pressured'])
            totals[opp][arm]=total
        for metric in ('forward_rate','score'):
            estimate,bootstrap = {},{}
            for arm,games in groups.items():
                numerator = np.array([sum(g['forward' if metric=='forward_rate' else 'score']
                                     for g in games if g['seed']==s) for s in SEEDS])
                denom = np.array([sum(g['pressured'] if metric=='forward_rate' else 1
                                 for g in games if g['seed']==s) for s in SEEDS])
                estimate[arm] = numerator.sum()/denom.sum()
                bootstrap[arm] = numerator[indices].sum(1)/denom[indices].sum(1)
            paired[opp][metric] = dict(delta=estimate['support']-estimate['original'],
                ci95=np.quantile(bootstrap['support']-bootstrap['original'],[.025,.975]).tolist())
    REPORT.mkdir(parents=True,exist_ok=True)
    write_table(REPORT/'games.csv',rows)
    atomic_write_json(REPORT/'summary.json',dict(totals=totals,paired=paired))
    shutil.copyfile(ROOT/'protocol.json',REPORT/'protocol.json')


def main():
    from importlib.metadata import version
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=8)
    args = p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    marker = ROOT/'protocol.json'
    plan = dict(seeds=SEEDS,sides=['left','right'],arms=list(ARMS),opponents=OPPONENTS,
                policy=fingerprint(AGENT.as_posix()),opponent_hashes={k:fingerprint(v) for k,v in OPPONENTS.items()},
                hashes={str(f):sha(f) for f in (__file__,'scripts/investigate_pressure_pass.py','scripts/scripted_e10.py')},
                gfootball=version('gfootball'),primary='template, possessions with any strict forward lane / pressured possessions')
    if marker.exists() and read(marker)!=plan:
        raise ValueError('Inputs changed since last run')
    atomic_write_json(marker,plan)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(play,product(SEEDS,plan['sides'],OPPONENTS,ARMS)))
    summarize(rows)


if __name__=='__main__':
    main()
