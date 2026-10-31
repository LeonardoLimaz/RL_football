"""D5 correction: preserve adjacent earlier requests, without adding contacts.

V1 stays frozen for reproducing E6/D4/D5. V2 changes only request attribution
for an existing candidate, within the same 12-step window. No larger contact
radius and no new candidates from remote commands.
"""
from collections import deque
from core.football_events import FootballEventTracker


class FootballEventTrackerV2(FootballEventTracker):
    def reset(self):
        super().reset()
        self.request_history=deque(maxlen=self.config.request_window+2)

    def transition(self,before,action,after,step,done=False):
        boundary=before['game_mode']!=after['game_mode'] or list(before['score'])!=list(after['score'])
        if boundary:
            self.request_history.clear()
        else:
            self.request_history.append((int(step),int(before['active']),int(action)))
        events=super().transition(before,action,after,step,done)
        history={s:(p,a) for s,p,a in self.request_history}
        for event in events:
            if event['kind']!='kick_candidate': continue
            requests=event['request_steps']
            first=min(requests)-1
            while step-first<=self.config.request_window and history.get(first)==(event['player'],event['action']):
                requests.insert(0,first)
                first-=1
            if step-first>self.config.request_window and history.get(first)==(event['player'],event['action']):
                # A command sequence predates the attribution window. We cannot
                # tell whether an omitted earlier request caused this contact.
                event['ambiguous']=True
                self.flight['ambiguous']=True
            # V1 shares this list with the live flight, so later goal/assist
            # candidates inherit exactly the same corrected request group.
        if done: self.request_history.clear()
        return events


def analyze_v2(rows):
    tracker=FootballEventTrackerV2(); events=[]
    for r in rows:
        events.extend(tracker.transition(r['before'],r['action'],r['after'],r['step'],r.get('done',False)))
    return events
