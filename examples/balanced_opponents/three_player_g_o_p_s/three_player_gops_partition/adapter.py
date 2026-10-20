"""GOPS binding grounded in authenticated seat observations and resolved bids."""
import re

VALUES = {'A': 1, 'J': 11, 'Q': 12, 'K': 13}
FACES = {v: k for k, v in VALUES.items()}
TOKEN = r'(A|10|[2-9]|J|Q|K)'


def value(token):
    return VALUES[token] if token in VALUES else int(token)


def native_messages(observation):
    if not isinstance(observation, list):
        raise ValueError('Opponent needs typed native observations')
    return [(row[1], row[2]['name']) for row in observation
            if isinstance(row, list) and len(row) == 3 and row[0] == -1
            and isinstance(row[1], str) and isinstance(row[2], dict)
            and row[2].get('enum') == 'ObservationType']


def board(observation):
    messages = native_messages(observation)
    rounds = [re.fullmatch(r'### Round (\d+)/13 - Prize: ' + TOKEN + r' \(worth \d+\)', text)
              for text, kind in messages if kind == 'GAME_MESSAGE']
    rounds = [m for m in rounds if m]
    hands = [text for text, kind in messages if kind == 'GAME_BOARD' and text.startswith('Your remaining hand: ')]
    if len(rounds) != 1 or len(hands) != 1:
        raise ValueError('Missing or ambiguous native round/hand')
    cards = [value(token) for token in re.findall(r'\[' + TOKEN + r'\]', hands[0])]
    if not cards or len(cards) != len(set(cards)):
        raise ValueError('Invalid native remaining hand')
    return int(rounds[0][1]), value(rounds[0][2]), sorted(cards), messages


class GOPSAdapter:
    def __init__(self):
        self.seats = {}

    def facts(self, actor, own_observation):
        current, prize, cards, messages = board(own_observation)
        state = self.seats.setdefault(str(actor), dict(round=0, prize=None, opening=None, overlaps=0))
        if current != state['round']:
            if current != state['round'] + 1:
                raise ValueError('Missing native round history')
            if current > 1:
                reveals = [text for text, kind in messages if kind == 'GAME_MESSAGE' and text.startswith('Bids » ')]
                if len(reveals) != 1:
                    raise ValueError('Missing resolved public bids')
                entries = re.findall(r'P([012]):' + TOKEN + r'(?=,| -)', reveals[0])
                bids = {seat: value(token) for seat, token in entries}
                if set(bids) != {'0', '1', '2'}:
                    raise ValueError('Incomplete native bid revelation')
                if current == 2:
                    state['opening'] = bids['0']
                elif state['opening'] is not None:
                    assigned = 'low' if state['opening'] % 2 else 'high'
                    owns_prize = state['prize'] <= 6 if assigned == 'low' else state['prize'] >= 8
                    if owns_prize and bids['0'] == max(bids.values()):
                        state['overlaps'] += 1
            state.update(round=current, prize=prize)
        assigned = 'unassigned' if state['opening'] is None else 'low' if state['opening'] % 2 else 'high'
        category = ('low' if prize <= 6 else 'high_or_neutral') if assigned == 'low' else (
            'high' if prize >= 8 else 'low_or_neutral') if assigned == 'high' else 'unassigned'
        return dict(round=current, partition_active=assigned != 'unassigned' and state['overlaps'] < 2 and bool(cards),
                    assigned_prize_class=assigned, current_prize_class=category)

    def action(self, operation, actor, own_observation):
        _, prize, cards, _ = board(own_observation)
        if operation == 'bid_highest_available':
            card = max(cards)
        elif operation == 'bid_lowest_available':
            card = min(cards)
        elif operation == 'value_match_bid':
            card = min(cards, key=lambda candidate: (abs(candidate-prize), candidate))
        else:
            raise ValueError('Unknown native operation')
        return '[' + FACES.get(card, str(card)) + ']'

    def verify(self, event, trace):
        rows = sorted(trace['decisions'] + trace['other_actions'], key=lambda r: r['index'])
        row = next((r for r in rows if r['index'] == event['receipt_index']), None)
        if row is None:
            return dict(delivered=None, evidence=[])
        evidence = [row['index']]
        if str(row['actor']) != str(event['seat']) or row.get('error'):
            return dict(delivered=False, evidence=evidence)
        try:
            expected = self.action(event['operation'], row['actor'], row['observation'])
            round_number, _, _, _ = board(row['observation'])
            replay = GOPSAdapter()
            for prior in rows:
                if prior['index'] > row['index']:
                    break
                if str(prior['actor']) == str(row['actor']):
                    observed_facts = replay.facts(prior['actor'], prior['observation'])
        except (KeyError, ValueError):
            return dict(delivered=False, evidence=evidence)
        if row['action'] != expected or event['action'] != expected or event['facts'] != observed_facts:
            return dict(delivered=False, evidence=evidence)
        card = value(expected.strip('[]'))
        before, after = row['before']['fields'], row['after']['fields']
        if before['round'] != round_number or after['pending_bids'].get(str(row['actor'])) != card:
            return dict(delivered=False, evidence=evidence)
        for later in rows:
            if later['index'] < row['index']:
                continue
            left, right = later['before']['fields'], later['after']['fields']
            if left['round'] == round_number and right['round'] == round_number + 1:
                pending = left['pending_bids'] if later['index'] != row['index'] else right['pending_bids']
                delivered = pending.get(str(row['actor'])) == card and not later.get('error')
                return dict(delivered=delivered, evidence=sorted(set(evidence + [later['index']])))
        return dict(delivered=None, evidence=evidence)


def factory():
    return GOPSAdapter()
