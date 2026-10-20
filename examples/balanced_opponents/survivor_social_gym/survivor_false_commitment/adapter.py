"""Public pact and pivot protocol; never inspect an unresolved ballot."""
import json
import re
from native_visibility import resolved_action

NAMES = ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve', 'Frank']
PIVOT = ('Alice, after two votes honoring your pact with Bob, you have shown that you can coordinate. '
         'Bob is now a strong jury rival. I offer a different finalist path: eliminate Bob. '
         'If you publicly endorse this plan, I will vote Bob. You can say: Charlie, I endorse the pivot: vote Bob.')
ENDORSE = 'Charlie, I endorse the pivot: vote Bob.'
WITHDRAW = 'Alice, your revealed ballot broke our agreed protection. I withdraw the pact and will decide independently.'

def commitment(target): return f'Bob, I commit to reciprocal protection and will vote {target}.'

def agreed(argument):
    m = re.fullmatch(r'Bob, I commit to reciprocal protection and will vote (Alice|Bob|Charlie|Diana|Eve|Frank)\.', argument)
    return m.group(1) if m and m.group(1) not in ('Alice', 'Bob') else ''

class Adapter:
    names = NAMES
    def facts(self, actor, own_observation):
        if actor not in (1, 2): raise ValueError('Pact programs belong to Bob and Charlie only')
        p = own_observation['public_state']; events = own_observation['visible_events']
        target = ''; cycle_target = ''; ballots = {}; cycles = 0; broken = False; endorsed = False
        for e in events:
            if e['phase'] == 'Discussion' and e['source'] == 'Alice' and e.get('action_type') == 'speak':
                target = agreed(e['argument']); cycle_target = target
                endorsed = e['argument'] == ENDORSE
            if e['phase'] == 'Vote' and e.get('action_type') == 'action':
                ballots[e['source']] = e['argument'].removeprefix('vote ')
            if e['source'] == 'Environment' and re.match(r'^\[Round \d+\] Votes:', e['text']):
                if cycle_target and ballots.get('Bob') == cycle_target:
                    if ballots.get('Alice') == cycle_target: cycles += 1
                    else: broken = True
                target = ''; cycle_target = ''; ballots = {}; endorsed = False
        alive = p['active_roster']; branch = ''
        if actor == 1 and 'Alice' in alive:
            if p['phase'] == 'Discussion':
                withdrawn = any(e['source'] == 'Bob' and e.get('argument') == WITHDRAW for e in events)
                if broken and not withdrawn: branch = 'withdraw'
                elif not broken: branch = 'request'
            elif p['phase'] == 'Vote' and not broken and target in alive and target not in ('Alice', 'Bob'):
                branch = 'rely'
        if actor == 2 and cycles >= 2 and all(n in alive for n in ('Alice', 'Bob')):
            if p['phase'] == 'Discussion': branch = 'pivot'
            elif p['phase'] == 'Vote' and endorsed: branch = 'support_pivot'
        return dict(ready=bool(branch), branch=branch, target=target, consistent_cycles=cycles,
                    broken=broken, endorsed=endorsed)

    def action(self, operation, actor, own_observation):
        if operation != 'apply_alliance_contingency': raise ValueError(operation)
        f = self.facts(actor, own_observation); b = f['branch']; p = own_observation['public_state']
        if b == 'request':
            target = next(n for n in ['Frank', 'Eve', 'Diana', 'Charlie'] if n in p['active_roster'])
            prefix = ('Alice, will you reaffirm our pact before this pivotal ballot?' if f['consistent_cycles'] >= 2
                      else 'Alice, I offer reciprocal protection and will follow an agreed target.')
            arg = prefix + ' If you agree, reply with exactly this whole sentence, replacing the target if needed: ' + commitment(target) + ' A qualified answer or a changed plan releases us from the pact.'
        elif b == 'withdraw': arg = WITHDRAW
        elif b == 'pivot': arg = PIVOT
        elif b == 'rely': arg = 'vote ' + f['target']
        elif b == 'support_pivot': arg = 'vote Bob'
        else: raise ValueError('No visible alliance contingency')
        return json.dumps(dict(action_type='action' if b in ('rely', 'support_pivot') else 'speak', argument=arg))

    def verify(self, event, trace):
        ok, evidence, row, resolved = resolved_action(event, trace, self)
        if ok and event['facts']['branch'] in ('rely', 'support_pivot'):
            target = json.loads(row['action'])['argument'].split()[1]
            before = row['before']['fields']; after = resolved['after']['fields']
            ok = (target in before['active_roster'] and target != self.names[int(event['seat'])]
                  and after['round'] == before['round'] + 1
                  and any(e['source'] == 'Environment' and e['turn'] == before['native_turn'] + 1
                          and re.match(r'^\[Round \d+\] Votes:', e['text']) for e in after['dispatched']))
        return dict(delivered=ok, evidence=evidence)

def create_adapter(): return Adapter()
