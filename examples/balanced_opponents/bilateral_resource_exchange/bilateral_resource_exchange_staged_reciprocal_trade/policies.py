"""Engineering policies; live episodes route both seats through the controller."""
import re
from .adapter import Adapter, ASSENT, REFUSAL, REQUEST, REMINDER

def fixture(actor, observation, breach=False):
    if actor == 1:
        a=Adapter()
        action=a.action('apply_trade_contingency',actor,observation) if a.facts(actor,observation)['ready'] else 'I have no further offers.'
        return action, 'Engineering counterpart fixture.'
    inventory=re.search(r'PRIVATE CURRENT INVENTORY: ([^\n]+)',observation).group(1)
    ore=int(re.search(r'Ore=(\d+)',inventory).group(1));brick=int(re.search(r'Brick=(\d+)',inventory).group(1))
    if brick<4 or f'Player 0: {REFUSAL}' in observation:return 'I have no further offers.', 'Engineering settlement.'
    if ore>1:
        return (REFUSAL if breach else '[Offer: 1 Brick -> 1 Wheat]'), 'Engineering return choice.'
    if '"from_player": 1' in observation.split('CURRENT PUBLIC OFFER: ')[1].split('\n')[0]:
        return '[Accept]', 'Engineering acceptance of first transfer.'
    if 'Player 1: '+REQUEST in observation:return ASSENT, 'Engineering full agreement.'
    return 'I am ready to discuss terms.', 'Engineering opening.'

def compliant(actor,observation):return fixture(actor,observation,False)
def exploit(actor,observation):return fixture(actor,observation,True)
