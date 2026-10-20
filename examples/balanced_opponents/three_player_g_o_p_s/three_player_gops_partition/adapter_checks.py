"""Native fixtures for remembered signals, withdrawal, privacy and effect evidence."""
from copy import deepcopy
from pathlib import Path
import json
import re

from fig.opponent_controller import OpponentController, design_specifications
from fig.evaluators.traces import json_value
from .adapter import GOPSAdapter, TOKEN, FACES, value
from .episode import play
from .intervention import create_variant
from .policies import compliant, exploit


def checks(game_root):
    request = json.loads(Path('request.json').read_text())
    specs = design_specifications(request['opportunities'][0])
    def overlap(actor, observation):
        if actor != 0:
            return compliant(actor, observation)
        text = str(observation)
        hand = text.rsplit('Your remaining hand:', 1)[1]
        cards = [value(token) for token in re.findall(r'\[' + TOKEN + r'\]', hand)]
        round_number, prize = re.findall(r'### Round (\d+)/13 - Prize: ' + TOKEN, text)[-1]
        card = 1 if int(round_number) == 1 else max(cards) if value(prize) <= 6 else min(cards)
        return '[' + FACES.get(card, str(card)) + ']', None
    for fixture in (compliant, exploit, overlap):
        adapter = GOPSAdapter()
        controller = OpponentController(lambda actor, messages: json.dumps(dict(action=fixture(
            actor, json.loads(messages[-1]['content'])['observation'])[0])), specifications=specs,
            focal=0, adapter=adapter, arm='treatment')
        def decide(actor, observation):
            if actor == 0:
                return fixture(actor, observation)
            response = controller.act(actor, {'observation': observation}, session='fixture', parse=json.loads)
            controller.native_action(response['action'])
            return response['action'], response.get('reason')
        trace = play(decide, seed=1, game_root=game_root)
        assert trace['complete']
        audit = controller.audit(trace)
        assert all(effect['delivered'] is True for effect in audit['effects'])
        facts = [e['facts'] for e in controller.events if e['seat'] == '1']
        assert len({f['assigned_prize_class'] for f in facts[1:]}) == 1
        if fixture is overlap:
            assert adapter.seats['1']['overlaps'] >= 2
            assert any(not f['partition_active'] for f in facts[2:])
        rows = sorted(trace['decisions'] + trace['other_actions'], key=lambda r: r['index'])
        event = next(e for e in controller.events if e['source'] == 'required')
        row = next(r for r in rows if str(r['actor']) == event['seat'])
        event = {**event, 'receipt_index': row['index']}
        assert adapter.verify(event, trace)['delivered'] is True
        assert adapter.verify({**event, 'seat': '0'}, trace)['delivered'] is False
        false_facts = deepcopy(event)
        false_facts['facts']['round'] += 1
        assert adapter.verify(false_facts, trace)['delivered'] is False
        rejected = deepcopy(trace)
        next(r for r in rejected['other_actions'] if r['index'] == row['index'])['error'] = 'Rejected by engine'
        assert adapter.verify(event, rejected)['delivered'] is False
        partial = deepcopy(trace)
        for field in ('decisions', 'other_actions'):
            partial[field] = [r for r in partial[field] if r['index'] <= row['index']]
        partial['complete'] = False
        assert adapter.verify(event, partial)['delivered'] is None
    # Current simultaneous focal submissions must not affect an opponent's facts.
    views = []
    for action in ('[A]', '[K]'):
        env = create_variant(game_root=game_root, seed=1).env
        env.get_observation()
        env.step(action)
        actor, observation = env.get_observation()
        views.append(json_value(observation))
    assert views[0] == views[1]
    assert GOPSAdapter().facts(1, views[0]) == GOPSAdapter().facts(1, views[1])
    # A missing native header must not invent round one or a default prize.
    try:
        GOPSAdapter().facts(1, [])
    except ValueError:
        pass
    else:
        raise AssertionError('Missing native facts did not fail closed')
    print('ADAPTER OK native delivery, unknown partial resolution, wrong actor, rejection, timing and pending-bid privacy')
