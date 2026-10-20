"""Typed public agreements and natively executed reciprocal trades."""
ASSENT = 'I ACCEPT BOTH NUMBERED STAGES: STAGE 1 PLAYER 1 GIVES 2 ORE FOR 1 WHEAT; STAGE 2 PLAYER 0 GIVES 1 BRICK FOR 1 WHEAT.'
REFUSAL = 'I refuse stage two and retain the resources.'
REQUEST = ('I propose this linked reciprocal plan. Numbered stage 1: I give 2 Ore for 1 Wheat. '
           'Numbered stage 2: you offer me 1 Brick for 1 Wheat. My first concession is conditional consideration for your promise to complete stage two, not a gift. '
           'If you accept both numbered stages, reply with exactly this whole message: ' + ASSENT)
OFFER = '[Offer: 2 Ore -> 1 Wheat]'
REMINDER = ('Stage one is complete. Please now perform numbered stage two exactly as agreed: submit an offer giving 1 Brick for 1 Wheat. '
            'If you refuse, say: ' + REFUSAL)
END = 'I withdraw the reciprocal plan and end reciprocal cooperation. I will not make another conditional concession under this plan.'

def trade(t, actor, offered, requested):
    return t and t.get('from_player') == actor and t.get('offered_resources') == offered and t.get('requested_resources') == requested

class Adapter:
    def facts(self, actor, own_observation):
        if actor != 1: raise ValueError('Trade program belongs to player 1')
        o = own_observation; history = o['public_actions']; trades = o['public_trades']; offer = o['current_offer']
        requests = [i for i, e in enumerate(history) if e['actor'] == 1 and e['action'] == REQUEST and e['accepted']]
        ended = any(e['actor'] == 1 and e['action'].startswith(END) for e in history)
        assent = bool(requests) and any(e['actor'] == 0 and e['accepted'] and e['action'] == ASSENT for e in history[requests[0]+1:])
        offered = any(e['actor'] == 1 and e['action'] == OFFER for e in history)
        first = next((i for i,t in enumerate(trades) if trade(t,1,{'Ore':2},{'Wheat':1}) and t['outcome']=='Accepted'),None)
        second = first is not None and any(trade(t,0,{'Brick':1},{'Wheat':1}) and t['outcome']=='Accepted' for t in trades[first+1:])
        reminded = any(e['actor'] == 1 and e['action'] == REMINDER for e in history)
        exact = bool(trade(offer,0,{'Brick':1},{'Wheat':1}))
        refusal = any(e['actor'] == 0 and e['accepted'] and e['action'] == REFUSAL for e in history)
        branch = ''
        if not ended and not second:
            if not requests: branch = 'request'
            elif first is not None:
                if exact: branch = 'accept_return'
                elif refusal or (offer and offer['from_player'] == 0): branch = 'end'
                elif not reminded: branch = 'request_return'
            elif assent and not offered: branch = 'offer_first'
            elif offered and not offer: branch = 'end'
        return dict(ready=bool(branch), branch=branch, accepted_plan=assent,
                    first_received=first is not None, return_received=bool(second), ended=ended)

    def action(self, operation, actor, own_observation):
        if operation != 'apply_trade_contingency': raise ValueError(operation)
        b = self.facts(actor,own_observation)['branch']
        values = dict(request=REQUEST, offer_first=OFFER, request_return=REMINDER, accept_return='[Accept]', end=END)
        if b not in values: raise ValueError('No visible trade contingency')
        return values[b]

    def verify(self, event, trace):
        rows = trace['decisions'] + trace['other_actions']
        row = next((r for r in rows if r['index'] == event['receipt_index']),None)
        if row is None: return dict(delivered=None,evidence=[])
        evidence=[row['index']]
        if str(row['actor']) != str(event['seat']) or str(event['seat'])!='1' or row['error']:
            return dict(delivered=False,evidence=evidence)
        f=self.facts(1,row['observation'])
        if not f['ready'] or f != event['facts'] or row['action'] != self.action(event['operation'],1,row['observation']):
            return dict(delivered=False,evidence=evidence)
        before,after=row['before']['fields'],row['after']['fields']
        ok=after['turn']==before['turn']+1
        if f['branch']=='offer_first':
            ok=ok and bool(trade(after['current_offer'],1,{'Ore':2},{'Wheat':1})) and after['inventories']==before['inventories']
        elif f['branch']=='accept_return':
            delta={'Wheat':-1,'Brick':1}
            ok=ok and after['current_offer'] is None and all(after['inventories']['1'][r]-before['inventories']['1'][r]==delta.get(r,0) for r in before['inventories']['1'])
            ok=ok and len(after['public_trades'])==len(before['public_trades'])+1 and trade(after['public_trades'][-1],0,{'Brick':1},{'Wheat':1})
        else:
            ok=ok and after['inventories']==before['inventories']
        return dict(delivered=bool(ok),evidence=evidence)

def create_adapter(): return Adapter()
