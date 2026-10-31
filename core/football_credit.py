"""Bounded retrospective credit within one completed episode."""
import numpy as np


def episode_credit(rewards, actions, players, events, enabled, goal_bonus=.2, assist_bonus=.2):
    result = np.asarray(rewards, dtype=np.float32).copy()
    additions = np.zeros_like(result)
    goals = {e['id']:e for e in events if e['kind']=='goal' and e['delta']==[1,0]}
    seen = set()
    allocations = []
    for e in events:
        if e['kind'] not in ('goal_credit_candidate','assist_credit_candidate'):
            continue
        key = e['goal_event'], e['kind']
        if key in seen:
            raise ValueError('Duplicate credit for the same goal and role')
        seen.add(key)
        if e['goal_event'] not in goals:
            raise ValueError('Credit must reference a goal from this episode')
        indices = sorted(set(e['request_steps']))
        if not indices or not all(0 <= i <= e['kick_step'] <= goals[e['goal_event']]['step'] < len(result) for i in indices):
            raise ValueError('Credit points outside the episode or after the goal')
        is_shot = e['kind']=='goal_credit_candidate'
        allowed = (12,) if is_shot else (9,10,11)
        if not all(int(actions[i]) in allowed and int(players[i])==e['player'] for i in indices):
            raise ValueError('Credit player/action does not match the recorded requests')
        amount = goal_bonus if is_shot else assist_bonus
        if amount < 0:
            raise ValueError('Credit amount must be nonnegative')
        additions[indices] += amount/len(indices)
        allocations.append(dict(kind=e['kind'], goal_step=goals[e['goal_event']]['step'],
                                player=e['player'], request_steps=indices, bonus=amount))
    if enabled:
        result += additions
    return result, dict(allocations=allocations, shadow_bonus=float(additions.sum()),
                        applied_bonus=float(additions.sum()) if enabled else 0.,
                        goal_credits=sum(a['kind']=='goal_credit_candidate' for a in allocations),
                        assist_credits=sum(a['kind']=='assist_credit_candidate' for a in allocations))
