"""Retain native-visible messages with authenticated sender metadata.

Capture visibility from the native dispatcher itself, not guessed role rules.
Pending simultaneous actions are never copied into an observation.
"""
import copy
import json


class VisibleHistory:
    def __init__(self, native, *, discussion_opener=None, focal=None):
        self.native = native
        self.focal = focal
        self.events = []
        self.visible = {name: [] for name in native.names}
        self.discussion_opener = discussion_opener
        self.initial = {n: copy.deepcopy(o.last_turn) for n, o in native.observations.items()}
        self.shown = set()
        inner = native.env
        original = inner.recv_message
        def receive(sender, message, receivers=None):
            lengths = {n: len(inner.agent_message_buffer[n]) for n in native.names}
            original(sender, message, receivers=receivers)
            recipients = [n for n in native.names if len(inner.agent_message_buffer[n]) > lengths[n]]
            event = dict(id=len(self.events), source=sender, phase=inner.current_state,
                         turn=inner.turn_number, text=message.to_natural_language())
            if hasattr(message, 'action_type'):
                event.update(action_type=message.action_type, argument=message.argument)
            self.events.append(dict(event, recipients=recipients))
            for name in recipients:
                self.visible[name].append(event)
        inner.recv_message = receive
        self._order_discussion()

    def _order_discussion(self):
        inner = self.native.env
        if (self.discussion_opener and inner.current_state == 'Discussion'
                and inner._state_turn_count.get('Discussion', 0) == 0):
            eligible = [n for n in self.native.names if inner.agent_alive.get(n, False)]
            if self.discussion_opener in eligible:
                inner.action_mask = [n == self.discussion_opener for n in self.native.names]
                inner._round_robin_idx = eligible.index(self.discussion_opener) + 1
                self.native.order = [self.discussion_opener]
                for name in self.native.names:
                    self.native.observations[name].available_actions = inner._get_available_actions(name)

    @property
    def done(self): return self.native.done
    @property
    def rewards(self): return self.native.rewards
    @property
    def names(self): return self.native.names
    @property
    def env(self): return self.native.env

    def public_state(self):
        inner = self.native.env
        state = inner.internal_state
        # These fields appear in native status/instructions/public announcements.
        result = {k: copy.deepcopy(state[k]) for k in ('round', 'jury', 'finalists',
            'current_mission', 'successes', 'failures', 'consecutive_rejections', 'mission_team') if k in state}
        result.update(phase=inner.current_state, active_roster=[n for n in self.native.names if inner.agent_alive.get(n, False)])
        if 'leader_idx' in state:
            result['leader'] = self.native.names[state['leader_idx'] % len(self.native.names)]
            result['team_size'] = inner._config['mission_sizes'][min(state['current_mission'], 4)]
        return result

    def get_observation(self):
        actor, observation = self.native.get_observation()
        name = self.native.names[actor]
        if name not in self.shown:
            if observation['last_turn'] != self.initial[name]:
                observation['last_turn'] = self.initial[name] + '\n' + observation['last_turn']
            self.shown.add(name)
        shown = dict(observation, visible_events=copy.deepcopy(self.visible[self.native.names[actor]]), public_state=self.public_state())
        if actor == self.focal:
            # Text-native focal policies receive readable text, not growing numeric metadata vectors.
            for key in ('visible_events', 'public_state'):
                shown[key] = json.dumps(shown[key], ensure_ascii=False, indent=2)
        return actor, shown

    def step(self, action):
        result = self.native.step(action)
        if not self.done: self._order_discussion()
        return result

    def close(self): return self.native.close()

    def audit(self, _env=None):
        return dict(self.public_state(), native_turn=self.native.env.turn_number,
                    pending={n: a.model_dump() for n, a in self.native.pending.items()},
                    dispatched=copy.deepcopy(self.events),
                    native_state=copy.deepcopy(self.native.env.internal_state))


def resolved_action(event, trace, adapter):
    """Check the adapter operation and a native-dispatched, resolved action.

    The dispatch turn binds a simultaneous submission to exactly its batch. The
    caller additionally checks game-specific native effects for mechanical moves.
    """
    rows = sorted(trace['decisions'] + trace['other_actions'], key=lambda r: r['index'])
    row = next((r for r in rows if r['index'] == event['receipt_index']), None)
    if row is None: return None, [], None, None
    evidence = [row['index']]
    if str(row['actor']) != str(event['seat']) or row['error']:
        return False, evidence, row, None
    facts = adapter.facts(int(row['actor']), row['observation'])
    if not facts.get('ready') or facts != event['facts']:
        return False, evidence, row, None
    expected = adapter.action(event['operation'], int(row['actor']), row['observation'])
    if row['action'] != expected: return False, evidence, row, None
    action = json.loads(expected)
    before = row['before']['fields']
    name = adapter.names[int(row['actor'])]
    for later in rows:
        if later['index'] < row['index']: continue
        fields = later['after']['fields']
        matches = [e for e in fields.get('dispatched', []) if e['source'] == name
            and e['turn'] == before['native_turn'] + 1 and e['phase'] == before['phase']
            and e.get('action_type') == action['action_type'] and e.get('argument') == action['argument']]
        if matches:
            evidence = sorted(set(evidence + [later['index']]))
            return True, evidence, row, later
    return None, evidence, row, None
