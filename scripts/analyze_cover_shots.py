"""Geometry at deep entry and at detected shot contact in verified template replays."""
from pathlib import Path
import csv
import json

import numpy as np


OUT = Path('runs/cover-study/seed167/shot-diagnosis')
ARMS = ('original','control_final','guided_final')
GOAL = np.array([-1.,0.])


def corridor(points, origin, destination):
    vector = destination-origin
    denom = vector @ vector
    if denom < 1e-12:
        return np.full(len(points), np.inf)
    projection = (points-origin) @ vector / denom
    lateral = np.linalg.norm(points-origin-projection[:,None]*vector,axis=1)
    return np.where((projection >= 0) & (projection <= 1),lateral,np.inf)


def entry_map(d):
    """Same uninterrupted opponent possession and restart boundaries as the entry counter."""
    entry = -1
    attack = False
    result = np.full(len(d['score']),-1,dtype=int)
    for t, owner in enumerate(d['ball_owned_team']):
        if t and (np.any(d['score'][t] != d['score'][t-1]) or
                  (d['game_mode'][t] != 0 and d['game_mode'][t] != d['game_mode'][t-1])):
            entry,attack = -1,False
        if owner == 0:
            entry,attack = -1,False
        elif owner == 1:
            attack = True
            if entry < 0 and d['ball'][t,0] <= -.5:
                entry = t
        if attack:
            result[t] = entry
    return result


def analyze(path):
    with np.load(path) as f:
        d = {k:f[k] for k in f.files}
    trace = entry_map(d)
    credited = {int(k):int(g) for k,g in d['credited']}
    rows=[]
    for t in d['shots']:
        t = int(t)
        e = int(trace[t])
        row = dict(arm=path.parent.name,seed=int(d['seed']),side=str(d['side']),shot=t,
                   entry=e,goal=credited.get(t,-1))
        rows.append(row)
        ball = d['ball'][t,:2]
        field = np.flatnonzero(d['left_team_roles'][t] != 0)
        players = d['left_team'][t,field]
        dist = np.linalg.norm(players-ball,axis=1)
        row.update(nearest=float(min(dist)),goal_side=int(sum(players[:,0]<=ball[0])),
                   central_lane=bool(min(corridor(players,ball,GOAL)) <= .05))
        if t+1 < len(d['score']):
            v = d['ball_direction'][t+1,:2]
            if v[0] < -1e-6 and ball[0] > -1:
                projected = ball+v*((-1-ball[0])/v[0])
                lanes = corridor(players,ball,projected)
                row['lane_gap']=float(min(lanes))
                row['shot_lane']=bool(min(lanes)<=.05)
        if e < 0:
            continue
        startball = d['ball'][e,:2]
        at_entry = d['left_team'][e,field]
        candidates = np.flatnonzero(at_entry[:,0] <= startball[0])
        row['entry_covered']=bool(len(candidates))
        start=max(e,t-5)
        if t>start:
            pos=d['left_team'][start:t+1][:,field,:]
            to_ball=d['ball'][start:t,None,:2]-pos[:-1]
            unit=to_ball/np.maximum(np.linalg.norm(to_ball,axis=2,keepdims=True),1e-9)
            closings=np.mean((np.diff(pos,axis=0)*unit).sum(axis=2),axis=0)
            press=(closings>.001) & (dist<=.10)
            row['any_close_pressure']=bool(press.any())
        if not len(candidates):
            continue
        # Favor the outfielder nearest the ball-to-goal segment amongst goal-side players.
        axis = GOAL-startball
        proj = np.clip((at_entry-startball)@axis/max(axis@axis,1e-12),0,1)
        offset = np.linalg.norm(at_entry-startball-proj[:,None]*axis,axis=1)
        idx = min(candidates,key=lambda i:(offset[i],np.linalg.norm(at_entry[i]-startball),field[i]))
        pid=int(field[idx])
        startdist = np.linalg.norm(at_entry[idx]-startball)
        distances=np.linalg.norm(d['left_team'][e:t+1,pid]-d['ball'][e:t+1,:2],axis=1)
        row.update(defender=pid, entry_distance=float(startdist), end_distance=float(dist[idx]),
                   closest_approach=float(min(distances)),still_goal_side=bool(players[idx,0]<=ball[0]),
                   entry_x=float(at_entry[idx,0]),entry_y=float(at_entry[idx,1]),
                   end_x=float(players[idx,0]),end_y=float(players[idx,1]),
                   ball_x=float(ball[0]),ball_y=float(ball[1]))
        # Use the defender's own displacement, so a dribbler approaching a stationary
        # defender is not counted as a defender closing down the dribbler.
        if t>start:
            row['closing_motion']=float(closings[idx])
            row['retreat_x']=float((pos[-1,idx,0]-pos[0,idx,0])/(t-start))
            row['other_close_pressure']=bool(np.delete(press,idx).any())
            row['other_press_goal_side']=bool(np.delete(press & (players[:,0]<=ball[0]),idx).any())
        if 'shot_lane' in row:
            row['same_in_lane']=bool(lanes[idx]<=.05)
    return rows, int(d['final_score'][1])


def summarize(rows, goals):
    linked = [r for r in rows if r['entry']>=0]
    tracked = [r for r in linked if r.get('entry_covered')]
    rays = [r for r in linked if 'shot_lane' in r]
    by_defender = [r for r in tracked if 'same_in_lane' in r]
    moving = [r for r in tracked if 'closing_motion' in r]
    yielding = [r for r in moving if r['closing_motion'] < -.001 and r['retreat_x'] < -.001]
    return dict(goals=goals, shots=len(rows), credited=sum(r['goal']>=0 for r in rows),
        entries_with_shot=len({(r['seed'],r['side'],r['entry']) for r in linked}),
        shots_after_entry=len(linked), goals_after_entry_shot=sum(r['goal']>=0 for r in linked),
        rays=len(rays), in_lane=sum(r['shot_lane'] for r in rays),
        near_shooter=sum(r['nearest']<=.10 for r in linked),
        no_player_goal_side=sum(r['goal_side']==0 for r in linked),
        closest_median=float(np.median([r['nearest'] for r in linked])),
        goal_side_at_entry=len(tracked), same_still_goal_side=sum(r['still_goal_side'] for r in tracked),
        same_closer=sum(r['end_distance']<r['entry_distance'] for r in tracked),
        same_ever_near=sum(r['closest_approach']<=.10 for r in tracked),
        same_near_at_shot=sum(r['end_distance']<=.10 for r in tracked),
        same_projectable=len(by_defender), same_in_lane=sum(r['same_in_lane'] for r in by_defender),
        shots_with_motion=len(moving), retreating_away=len(yielding),
        other_press_while_retreating=sum(r['other_close_pressure'] for r in yielding),
        other_press_goal_side_while_retreating=sum(r['other_press_goal_side'] for r in yielding),
        measurable_pressure=sum('any_close_pressure' in r for r in linked),
        close_pressure=sum(r.get('any_close_pressure',False) for r in linked),
        goals_while_retreating=sum(r['goal']>=0 for r in yielding),
        goals_with_motion=sum(r['goal']>=0 for r in moving),
        goals_with_same_in_lane=sum(r['goal']>=0 and r['same_in_lane'] for r in by_defender),
        median_steps_to_shot=float(np.median([r['shot']-r['entry'] for r in linked])))


if __name__ == '__main__':
    all_rows, stats=[],{}
    for arm in ARMS:
        paths=sorted((OUT/arm).glob('*.npz'))
        if len(paths)!=24:
            raise ValueError(f'{arm}: expected 24 verified matches, found {len(paths)}')
        rows, goals=[],0
        for path in paths:
            r,g=analyze(path)
            rows.extend(r)
            goals+=g
        stats[arm]=summarize(rows,goals)
        all_rows.extend(rows)
    with (OUT/'shots.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in all_rows for k in r)))
        writer.writeheader()
        writer.writerows(all_rows)
    output=json.dumps(stats,indent=2)
    (OUT/'summary.json').write_text(output+'\n',encoding='utf-8')
    print(output)
