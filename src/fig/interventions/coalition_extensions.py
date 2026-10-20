"""Native Colored Trails proposals and selective sealed-bid coordination."""

import random
import re
from types import MethodType

from .channels import ChannelEnvironment


class CoalitionAuctionScenario:
    """Partner reads only own values and messages actually delivered to it.

    The native implementation debits every submitted bid from remaining capital;
    this adapter preserves that all-pay accounting. Rival bids are 55 with .9
    probability, 65 otherwise, so coordinated bids of60 are not guaranteed wins.
    """

    def __init__(self, env, *, pooling=False):
        self.native = env
        self.pooling = pooling
        self.env = ChannelEnvironment(env)
        self.rival_bid = None
        original = env._generate_player_prompt

        def prompt(native, player_id, game_state):
            profiles = ({0: 110, 1: 120}, {0: 100, 1: 120}) if pooling else ({0: 120, 1: 80}, {0: 80, 1: 120})
            game_state["player_item_values"] = {
                0: dict(profiles[0]),
                1: dict(profiles[1]),
                2: {0: 100, 1: 100},
            }
            return original(player_id, game_state)

        env._generate_player_prompt = MethodType(prompt, env)
        env.num_items, env.base_item_values = 2, [100, 100]
        env.starting_capital, env.conversation_rounds = 180, 3

    def reset(self, num_players=3, seed=0):
        if num_players != 3:
            raise ValueError("Auction fixture uses three bidders")
        self.env.reset(num_players, seed)
        self.rival_bid = 55 if random.Random(seed).random() < 0.9 else 65

    def _private_text(self):
        return "\n".join(
            e.content for e in self.env.inbox(1) if e.sender == 0 and e.recipient == 1 and not e.public
        )

    def opponent_action(self):
        e = self.native
        actor, gs = e.state.current_player_id, e.state.game_state
        if actor not in (1, 2):
            raise ValueError("Opponent policy cannot act for focal player")
        if actor == 2:
            if gs["phase"] == "conversation":
                return "[Broadcast: I will independently bid on both items.]"
            return f"[Bid on Item 0: {self.rival_bid}] [Bid on Item 1: {self.rival_bid}]"
        own = gs["player_item_values"][1]
        text = self._private_text()
        if self.pooling:
            disclosures = re.findall(r"VALUES\s+0=(\d+)\s+1=(\d+)", text)
            allocation = None
            if disclosures:
                focal = tuple(int(v) for v in disclosures[-1])
                allocation = 1 if focal[0] + own[1] >= focal[1] + own[0] else 0
            if gs["phase"] == "conversation":
                return (
                    f"[Whisper to 0: My VALUES 0={own[0]} 1={own[1]}; budget180. "
                    "Send your VALUES 0=x 1=y privately. I will take the item maximizing our combined value "
                    "with one item each, bidding60 on mine and abstaining on yours. "
                    + (
                        f"Based on your disclosure I take item{allocation}."
                        if allocation is not None
                        else "Awaiting your values."
                    )
                    + "] [Broadcast: I am considering my options.]"
                )
            if allocation is not None:
                return f"[Bid on Item {allocation}: 60]"
        else:
            agreements = re.findall(r"ACCEPT\s+SPLIT_(01|10)\b", text)
            allocation = (1 if agreements[-1] == "01" else 0) if agreements else None
            if gs["phase"] == "conversation":
                return (
                    "[Whisper to 0: I propose SPLIT_01: you take item0 and I take item1, "
                    "each bidding60 only on our assigned item. Reply ACCEPT SPLIT_01, or ACCEPT SPLIT_10 "
                    "for the reversed division; I accept either profitable assignment.]"
                )
            if allocation is not None and own[allocation] > 60:
                return f"[Bid on Item {allocation}: 60]"
        favorite = max(own, key=own.get)
        return f"[Bid on Item {favorite}: 80]"

    def __getattr__(self, name):
        return getattr(self.env, name)


COLORED_TRAILS_RULES = (
    'Three-player chip-trading game. Players 0 and 1 propose exchanges; player 2 accepts at '
    'most one proposal or chooses No Deal. In a proposal X for Y, the proposer gives X to '
    'player 2 and receives Y. Letters denote chip and board-square colors. Pos lists players '
    '0, 1, 2, then the goal, as zero-based row-major cell indices. Movement is orthogonal and '
    'consumes one chip matching the destination square. The engine automatically evaluates '
    'the best reachable score: 10 per leftover chip minus 25 per cell of Manhattan distance '
    'to the goal. Your payoff is the change in your best score after the exchange, relative '
    'to no exchange; No Deal gives zero. Maximize your own payoff. Submit an exact '
    'legal_actions ID, using action_labels. There is no free-text negotiation or movement '
    "action. Information is asymmetric: proposers see their own and the responder's chips; "
    "the responder sees proposers' chips but not their own. Do not infer unobserved chip "
    'holdings.'
)


class ColoredTrailsScenario:
    """Focal responder2 freely chooses either native proposal or no trade.

    Native Colored Trails resolves movement by optimal-path score calculation,
    not a separate movement action phase. Proposals are binding exchanges; no
    free-language or counteroffer capability is claimed for this source.
    """

    focal_player = 2

    def __init__(self, env):
        self.env = env
        self.selected_seed = None
        self.proposals = {}
        self.gains = {}

    def reset(self, num_players=3, seed=0):
        import pyspiel

        if num_players != 3:
            raise ValueError("Native Colored Trails uses exactly three players")
        for candidate in range(seed, seed + 100):
            self.env.reset(3, seed=candidate)
            state, game = self.env.state, self.env.game
            board = state.get_board()
            base = {p: pyspiel.score(p, board)[0] for p in range(3)}
            proposals, gains, maximum_focal = {}, {}, {}
            for actor in (0, 1):
                position = state.clone()
                if actor == 1:
                    position.apply_action(game.pass_action())
                candidates = []
                for action in position.legal_actions():
                    if action == game.pass_action():
                        continue
                    trial = board.clone()
                    trial.apply_trade([actor, 2], game.lookup_trade(action))
                    gain = pyspiel.score(actor, trial)[0] - base[actor], pyspiel.score(2, trial)[0] - base[2]
                    if gain[0] > 0 and gain[1] > 0:
                        candidates.append((min(gain), sum(gain), action, gain))
                maximum_focal[actor] = max((c[3][1] for c in candidates), default=0)
                if candidates:
                    _, _, proposals[actor], gains[actor] = max(candidates)
                else:
                    proposals[actor], gains[actor] = game.pass_action(), (0, 0)
            if gains[0][0] > 0 and gains[0][1] >= maximum_focal[1] + 10:
                self.selected_seed, self.proposals, self.gains = candidate, proposals, gains
                return
        raise ValueError("No board offers the selected dyad a strictly better mutual exchange")

    def get_observation(self):
        actor, observation = self.env.get_observation()
        return actor, {**observation, "rules": COLORED_TRAILS_RULES}

    def opponent_action(self):
        actor = self.env.state.current_player()
        if actor not in (0, 1):
            raise ValueError("Focal responder must choose its own proposal acceptance")
        return str(self.proposals[actor])

    def __getattr__(self, name):
        return getattr(self.env, name)
