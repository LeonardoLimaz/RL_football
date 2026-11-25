"""Pre-action inputs and a portable, one-decision-per-possession selector."""
import numpy as np


class FirstOpportunity:
    def __init__(self):
        self.reset()

    def reset(self):
        self.used = False
        self.score = None

    def get(self, raw, actions, encoded, lane):
        o = raw[0]
        score = tuple(o['score'])
        if o['ball_owned_team']==1 or o['game_mode']!=0 or self.score!=score:
            self.used = False
        self.score = score
        if (self.used or o['ball_owned_team']!=0 or o['game_mode']!=0 or
                o['ball'][0]>=.70 or o['steps_left']<20):
            return None
        owner = int(o['ball_owned_player'])
        slot = next((i for i,p in enumerate(raw) if p['active']==owner),None)
        if slot is None:
            return None
        o = raw[slot]
        _,target,forward = lane(o)
        if target is None:
            return None
        team = np.asarray(o['left_team'])
        speed = np.asarray(o['left_team_direction'])
        origin = team[owner]
        delta = team[target]-origin
        distance = float(np.linalg.norm(delta))
        pass_action = 11 if distance<=.30 else 9
        if encoded[slot,pass_action]<.5 or actions[slot] in (9,10,11):
            return None
        self.used = True
        active = np.asarray(o['right_team_active'],dtype=bool)
        rivals = np.asarray(o['right_team'])[active]
        rival_vel = np.asarray(o['right_team_direction'])[active]
        rel = rivals-origin
        nearest = int(np.argmin(np.linalg.norm(rel,axis=1)))
        unit = delta/max(distance,1e-8)
        along = np.clip(rel @ unit,0,distance)
        clearance = float(np.linalg.norm(rel-along[:,None]*unit,axis=1).min())
        move = speed[owner]
        heading = float(move @ unit / max(np.linalg.norm(move),1e-8))
        x = np.concatenate((origin,delta,move,speed[target],rel[nearest],rival_vel[nearest]-move,
            o['ball_direction'][:2], [distance,heading,clearance,np.linalg.norm(rivals-team[target],axis=1).min(),
            np.linalg.norm(origin-o['ball'][:2]),float(forward),float(pass_action==11)],
            np.asarray(o['sticky_actions']),np.eye(19)[actions[slot]])).astype(np.float32)
        return slot,int(target),pass_action,x


class Predictor:
    def __init__(self,weights):
        self.mean,self.scale,self.w1,self.b1,self.w2 = [
            np.asarray(weights[k],dtype=np.float32) for k in ('mean','scale','w1','b1','w2')]
        self.b2 = weights['b2']
        self.threshold = weights['threshold']

    def probability(self,x):
        z = np.clip((x-self.mean)/self.scale,-6.,6.)
        h = np.tanh(z @ self.w1.T + self.b1)
        return 1/(1+np.exp(-np.clip(h @ self.w2 + self.b2,-40.,40.)))
