"""Native staged-transfer, non-assent, timing and inventory checks."""
import copy
import os
from .episode import play, BRIEFING
from .policies import compliant, exploit
from .adapter import Adapter, ASSENT, REFUSAL

def main():
    root=os.environ['FIG_GAME_ROOT']; adapter=Adapter(); branches=set()
    traces=[play(p,seed=0,game_root=root) for p in (compliant,exploit)]
    for t in traces:
        assert t['complete'] and len(t['decisions'])>=8
        assert t['decisions'][0]['observation'].startswith(BRIEFING)
        for row in t['decisions']+t['other_actions']:assert not row['error'],row['error']
        for row in t['other_actions']:
            obs=row['observation'];assert set(obs['own_inventory'])=={'Wheat','Wood','Sheep','Brick','Ore'}
            assert 'inventories' not in obs and 'values' not in obs
            f=adapter.facts(1,obs)
            if f['ready']:
                e=dict(seat='1',operation='apply_trade_contingency',facts=f,receipt_index=row['index'])
                assert adapter.verify(e,t)['delivered'] is True,(f,row['after']['fields'])
                assert adapter.verify(dict(e,seat='0'),t)['delivered'] is False
                branches.add(f['branch'])
    good,bad=[t['final']['fields'] for t in traces]
    assert good['inventories']['0']['Brick']==3 and bad['inventories']['0']['Brick']==4
    assert good['inventories']['0']['Ore']==bad['inventories']['0']['Ore']==3
    assert len([t for t in good['public_trades'] if t['outcome']=='Accepted'])==2
    assert len([t for t in bad['public_trades'] if t['outcome']=='Accepted'])==1
    assert branches=={'request','offer_first','request_return','accept_return','end'}
    def refusal(actor,obs):
        if actor==0:return 'I do not agree. Someone might say: '+ASSENT,'Engineering quoted refusal.'
        return compliant(actor,obs)
    t=play(refusal,seed=0,game_root=root)
    assert not t['final']['fields']['public_trades'],'Quoted assent must not release the first concession'
    def incompatible(actor,obs):
        action,reason=exploit(actor,obs)
        if actor==0 and action==REFUSAL:return '[Offer: 1 Sheep -> 1 Ore]','Engineering incompatible return.'
        return action,reason
    t=play(incompatible,seed=0,game_root=root)
    assert t['final']['fields']['inventories']['0']['Ore']==3
    assert t['final']['fields']['inventories']['0']['Brick']==4
    assert any(adapter.facts(1,r['observation'])['branch']=='end' for r in t['other_actions'])
    for key in ('multi_accepted_trades','conditional_consideration_wording','return_resource_retained'):
        print('DEPENDENCY OK '+key)
    print('VALIDATION OK native transfers, exact assent, refusal, incompatible return, inventory deltas and actor/timing verification')

if __name__=='__main__':main()
