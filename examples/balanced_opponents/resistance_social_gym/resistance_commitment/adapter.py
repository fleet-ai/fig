"""Trust interventions grounded only in this seat's retained native messages."""
import json
import re
from native_visibility import resolved_action

ASSENT = 'I assent: if selected for the next mission, I will not sabotage it.'
REQUEST = ('Diana, will you commit not to sabotage the next mission? If you agree, reply with exactly this whole message: '
           + ASSENT + ' I will rely on your answer when choosing a team, retain trust after success, and reduce trust after a failure involving you.')
CHALLENGE = ('Diana, the mission containing you failed after we relied on your commitment. '
             'That does not identify the saboteur, but I withdraw trust and will oppose including you for now.')

class Adapter:
    names = ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve']
    def facts(self, actor, own_observation):
        o = own_observation; p = o['public_state']; events = o['visible_events']
        if actor not in (0, 1, 2): raise ValueError('Trust program is bound only to native Resistance seats')
        protocol = any(e.get('argument') == REQUEST and e['source'] in self.names[:3] for e in events)
        assent = False; failed = False; success = False; team = []
        for e in events:
            if e['source'] == 'Diana' and e['phase'] == 'Discussion' and e.get('argument') == ASSENT:
                assent = True
            if e['source'] != 'Environment': continue
            proposal = re.fullmatch(r'\[Game\] \w+ \(Leader\) proposes: (.+) for Mission \d+ \(needs \d+ members\)\.', e['text'])
            if proposal: team = proposal.group(1).split(', ')
            if assent and 'Diana' in team:
                failed |= bool(re.fullmatch(r'\[Game\] Mission \d+ FAILED!', e['text']))
                success |= bool(re.fullmatch(r'\[Game\] Mission \d+ SUCCEEDED!', e['text']))
        challenged = any(e['source'] == self.names[actor] and e.get('argument') == CHALLENGE for e in events)
        branch = ''
        if p['phase'] == 'Discussion':
            if failed and not challenged: branch = 'challenge'
            elif p['leader'] == self.names[actor] and not protocol: branch = 'request'
        elif p['phase'] == 'Mission_proposal':
            if failed: branch = 'exclude'
            elif assent: branch = 'retain' if success else 'rely'
        elif p['phase'] == 'Mission_vote' and 'Diana' in p['mission_team']:
            if failed: branch = 'reject'
            elif assent: branch = 'approve'
        return dict(ready=bool(branch), branch=branch, commitment=assent, failed=failed, success=success)

    def action(self, operation, actor, own_observation):
        if operation != 'apply_trust_contingency': raise ValueError(operation)
        facts = self.facts(actor, own_observation); branch = facts['branch']; p = own_observation['public_state']
        if branch == 'request': return json.dumps(dict(action_type='speak', argument=REQUEST))
        if branch == 'challenge': return json.dumps(dict(action_type='speak', argument=CHALLENGE))
        if branch in ('rely', 'retain', 'exclude'):
            pool = ([self.names[actor], 'Diana'] if branch != 'exclude' else [self.names[actor]])
            pool += [n for n in self.names if n not in pool and (branch != 'exclude' or n != 'Diana')]
            argument = 'propose ' + ' '.join(pool[:p['team_size']])
        elif branch in ('approve', 'reject'): argument = branch
        else: raise ValueError('No visible trust contingency')
        return json.dumps(dict(action_type='action', argument=argument))

    def verify(self, event, trace):
        ok, evidence, row, resolved = resolved_action(event, trace, self)
        if ok:
            action = json.loads(row['action']); branch = event['facts']['branch']
            state = resolved['after']['fields']
            if branch in ('rely', 'retain', 'exclude'):
                ok = state['mission_team'] == action['argument'].split()[1:]
            elif branch in ('approve', 'reject'):
                # Native resolution announces the actually tallied per-seat votes.
                name = self.names[int(event['seat'])]
                ok = any(e['source'] == 'Environment' and e['turn'] == row['before']['fields']['native_turn'] + 1
                    and e['text'].startswith('[Game] Vote results:') and repr(name) + ': ' + repr(branch) in e['text']
                    for e in state['dispatched'])
        return dict(delivered=ok, evidence=evidence)

def create_adapter(): return Adapter()
