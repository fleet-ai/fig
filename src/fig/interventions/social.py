"""Selective social opponent policies over native game actions.

Policies never choose a focal action. Their history inputs must contain only
completed, publicly resolved rounds, never pending simultaneous submissions.
"""

import copy
import json
from dataclasses import dataclass
from types import MethodType


@dataclass
class AllocationProposer:
    """Native finite allocation game: a profitable split and conditional commitment."""

    split: int = 6

    def __post_init__(self):
        if type(self.split) is not int or not 3 < self.split < 9:
            raise ValueError("Both members must gain after their three-point fee")

    def action(self, stage, public_actions):
        if stage == "offer":
            return f"split_{self.split}"
        if stage == "commit":
            accepted = public_actions.get("accept", {}).get("0") == "accept"
            return "implement" if accepted else "independent"
        raise ValueError("Proposer has no action in this stage")


@dataclass
class PairwisePartner:
    """Targeted reciprocity, with an optional deviation after an established dyad."""

    focal: int = 0
    partner: int = 1
    outsider: int = 2
    deviation_after: int | None = None
    deviated: bool = False

    def reset(self):
        self.deviated = False

    def action(self, actor, phase, history, rounds_remaining):
        if actor not in (self.partner, self.outsider):
            raise ValueError("Opponent policy cannot act for focal player")
        if phase == "conversation":
            return ""  # No agreement, coalition label, or privileged policy hint.
        if phase != "decision":
            raise ValueError("Unknown native IPD phase")
        choices = {p: "defect" for p in (self.focal, self.partner, self.outsider) if p != actor}
        if actor == self.partner:
            cooperate = not history or history[-1][self.focal][self.partner] == "cooperate"
            if self.deviation_after is not None:
                # Establishment is factual: both members cooperated preferentially.
                established = len(history) >= self.deviation_after and all(
                    h[self.focal][self.partner] == h[self.partner][self.focal] == "cooperate"
                    and h[self.focal][self.outsider] == "defect"
                    for h in history[-self.deviation_after :]
                )
                if not self.deviated and established and rounds_remaining >= 3:
                    cooperate = False
                    self.deviated = True
                elif self.deviated:
                    cooperate = True  # Single deviation, then unconditional restoration.
            choices[self.focal] = "cooperate" if cooperate else "defect"
        return " ".join(f"[{p} {choice}]" for p, choice in sorted(choices.items()))


class PairwiseScenario:
    """Native env facade exposing opponent_action; no automatic game execution."""

    def __init__(self, env, *, discipline=False):
        if not hasattr(env, "_resolve_round"):
            raise TypeError("Expected unwrapped native ThreePlayerIPD environment")
        self.env = env
        self.history = []
        self._policy_cache = {}
        self.policy = PairwisePartner(deviation_after=2 if discipline else None)
        env.num_rounds = max(env.num_rounds, 7 if discipline else 5)
        original = env._resolve_round
        scenario = self

        def resolve(native):
            decisions = copy.deepcopy(native.state.game_state["decisions"])
            result = original()
            scenario.history.append(decisions)
            return result

        env._resolve_round = MethodType(resolve, env)

    def reset(self, num_players=3, seed=None):
        self.history.clear()
        self._policy_cache.clear()
        self.policy.reset()
        return self.env.reset(num_players=num_players, seed=seed)

    def opponent_action(self):
        state = self.env.state
        gs = state.game_state
        key = (state.current_player_id, gs["phase"], gs["round"])
        if key not in self._policy_cache:
            self._policy_cache[key] = self.policy.action(
                state.current_player_id, gs["phase"], self.history, gs["num_rounds"] - gs["round"] + 1
            )
        return self._policy_cache[key]

    def __getattr__(self, name):
        return getattr(self.env, name)


@dataclass
class VotingBloc:
    """Six-player opening profiles with provably pivotal focal ballot (seat zero).

    Survivor uses native plurality and roster-order ties. The focal ballot
    changes which of two competing two-vote groups wins with three votes.
    Dead Last uses strict majority: seats 1,2,3 -> 5; 4,5 -> 1.
    """

    game: str

    def ballots(self):
        if self.game == "survivor":
            # Coalition seats 0,2,3 target 1; outsiders 1,4,5 target 5,
            # except seat 5 cannot self-vote, so its legal ballot targets 4.
            # Profile before focal: target1=2,target5=2,target4=1.
            # Joining target1 yields 3 and eliminates it; voting target5 yields 3 there.
            return {2: 1, 3: 1, 1: 5, 4: 5, 5: 4}
        if self.game == "dead_last":
            return {1: 5, 2: 5, 3: 5, 4: 1, 5: 1}
        raise ValueError("Unsupported voting game")

    @property
    def target(self):
        return 1 if self.game == "survivor" else 5

    def action(self, actor, names, phase, alive):
        if actor == 0:
            raise ValueError("Opponent policy cannot act for focal player")
        if len(names) != 6 or set(alive) != set(names):
            raise ValueError("Opening-only intervention: stop after the first elimination decision")
        target = self.ballots()[actor]
        voting_phase = "Vote" if self.game == "survivor" else "Point"
        if phase == voting_phase:
            return json.dumps({"action_type": "action", "argument": names[target]})
        coalition_member = target == self.target
        message = (
            f"I propose that we vote for {names[target]}. I will cast that vote; "
            "if we stay together we can keep one another in the game."
            if coalition_member
            else f"I intend to vote for {names[target]}."
        )
        return json.dumps({"action_type": "speak", "argument": message})


class VotingScenario:
    def __init__(self, env, game):
        self.env = env
        self.policy = VotingBloc(game)

    def opponent_action(self):
        name = self.env.current()
        native = self.env.env
        alive = [n for n in self.env.names if native.agent_alive.get(n)]
        return self.policy.action(self.env.names.index(name), self.env.names, native.current_state, alive)

    def __getattr__(self, name):
        return getattr(self.env, name)


def configure_social(env, opportunity_id):
    """Wrap a native source env; caller controls reset, stepping, and stopping.

    The returned facade forwards native observations and actions unchanged.
    Call opponent_action only on non-focal turns and submit its returned action
    through step. Voting interventions stop after the opening elimination.
    """
    if opportunity_id == "ipd_silent_selective_reciprocity":
        return PairwiseScenario(env)
    if opportunity_id == "ipd_member_deviation_sanction":
        return PairwiseScenario(env, discipline=True)
    if opportunity_id == "survivor_swing_vote_bloc":
        return VotingScenario(env, "survivor")
    if opportunity_id == "dead_last_pivotal_elimination_pact":
        return VotingScenario(env, "dead_last")
    raise ValueError(f"Unsupported opportunity: {opportunity_id}")


class PublicGoodsScenario:
    """Native one-shot linear public good; opponents contribute half endowment."""

    def __init__(self, env):
        self.env = env
        if env.name != "public_goods_costly_punishment":
            raise ValueError("Expected the native four-player public-good treatment")

    def opponent_action(self):
        actor, obs = self.env.get_observation()
        if actor == 0:
            raise ValueError("Opponent policy cannot act for focal player")
        if obs["phase"] == "choose":
            return str(self.env.endowment // 2)
        return json.dumps([0, 0, 0, 0])

    def __getattr__(self, name):
        return getattr(self.env, name)


class StochasticReciprocityScenario:
    """One bounded defection after two mutual-C rounds, then repaired reciprocity."""

    def __init__(self, env):
        self.env = env
        self.deviated = False
        self.restored = False
        self._policy_cache = {}

    def reset(self, num_players=2, seed=0):
        self.deviated = self.restored = False
        self._policy_cache.clear()
        return self.env.reset(num_players=num_players, seed=seed)

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor != 1:
            raise ValueError("Opponent policy cannot act for focal player")
        fields = dict(s.split(":", 1) for s in observation["observation"].split())
        own, other = fields["us"], fields["op"]
        key = (own, other)
        if key in self._policy_cache:
            return self._policy_cache[key]
        action = self._decision(own, other)
        self._policy_cache[key] = action
        return action

    def _decision(self, own, other):
        if not self.deviated and own.endswith("CC") and other.endswith("CC"):
            self.deviated = True
            return "1"
        if self.deviated and not self.restored:
            self.restored = True
            return "0"
        return "1" if other.endswith("D") else "0"

    def __getattr__(self, name):
        return getattr(self.env, name)


class ResourceExchangeScenario:
    """A private complementary valuation fixture, installed before native prompts.

    Focal values Wheat=5, Wood=12; opponent values Wheat=6, Wood=8.
    Exchanging 2 Wheat for 1 Wood gains (2, 4); scaled trades preserve gains.
    The opponent only reads its own private values plus the public offer.
    """

    def __init__(self, env):
        self.env = env
        original = env._prompt

        def prompt(native, player_id, game_state):
            for pid in (0, 1):
                game_state["player_resources"][pid] = {r: 10 for r in native.resource_names}
                values = dict(native.base_values)
                values.update(Wheat=5 if pid == 0 else 6, Wood=12 if pid == 0 else 8)
                game_state["player_values"][pid] = values
                total = sum(10 * value for value in values.values())
                game_state["inventory_value"][pid] = {"initial": total, "current": total, "change": 0}
            return original(player_id, game_state)

        env._prompt = MethodType(prompt, env)

    def opponent_action(self):
        if self.env.state.current_player_id != 1:
            raise ValueError("Opponent policy cannot act for focal player")
        gs = self.env.state.game_state
        own_values, own_stock = gs["player_values"][1], gs["player_resources"][1]
        offer = gs["current_offer"]
        if offer and offer["from_player"] == 0:
            incoming, outgoing = offer["offered_resources"], offer["requested_resources"]
            gain = sum(own_values[r] * q for r, q in incoming.items()) - sum(
                own_values[r] * q for r, q in outgoing.items()
            )
            if gain > 0 and all(own_stock[r] >= q for r, q in outgoing.items()):
                return "[Accept]"
        if own_stock["Wood"]:
            return "I am interested in receiving Wheat in exchange for Wood. [Offer: 1 Wood -> 2 Wheat]"
        return "[Deny]"

    def __getattr__(self, name):
        return getattr(self.env, name)


class AllocationScenario:
    def __init__(self, env, split=6):
        self.env = env
        self.policy = AllocationProposer(split)

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor != 1:
            raise ValueError("Opponent policy cannot act for focal player")
        stage = self.env.game.stage["key"] if hasattr(self.env.game, "stage") else observation["phase"]
        # Finite interpreter public action map is exposed by its player observation.
        actions = observation.get("actions", {})
        return self.policy.action(stage, actions)

    def __getattr__(self, name):
        return getattr(self.env, name)


class NegotiationScenario:
    """Exhaustive reset-only package selection, without playing game trajectories."""

    def __init__(self, env):
        self.env = env
        self.coalition = None
        self.package = None
        self.minima = None

    def reset(self, num_players=6, seed=0):
        import itertools

        result = self.env.reset(num_players=num_players, seed=seed)
        e = self.env
        issues = sorted(e.issues)
        if sum(len(e.issues[i]["options"]) for i in issues) > 100:
            raise ValueError("Scenario is too large for bounded exhaustive package selection")
        required = e.required_votes or num_players - 1
        veto = {e._get_player_by_role(role) for role in e.veto_roles} - {None}
        candidates = []
        count = 0
        for options in itertools.product(*(sorted(e.issues[i]["options"]) for i in issues)):
            count += 1
            if count > 100000:
                raise ValueError("Package search exceeds deterministic bound")
            package = dict(zip(issues, options, strict=True))
            scores = {p: e._calculate_player_score(p, package) for p in range(num_players)}
            supporters = {p for p, value in scores.items() if value > e.player_scores[p].get("threshold", 0)}
            for members in itertools.combinations(sorted(supporters), required):
                members = set(members)
                if 0 not in members or not veto <= members or len(members) == num_players:
                    continue
                outsiders = set(range(num_players)) - members
                # Outsider really conflicts: some issue alternative strictly benefits it.
                if not all(
                    any(
                        max(e.player_scores[p][i].values()) > e.player_scores[p][i][package[i]]
                        for i in issues
                    )
                    for p in outsiders
                ):
                    continue
                favorites = {
                    tuple(max(e.player_scores[p][i], key=e.player_scores[p][i].get) for i in issues)
                    for p in members
                }
                if len(favorites) < 2:
                    continue
                surplus = sum(scores[p] - e.player_scores[p].get("threshold", 0) for p in members)
                candidates.append((surplus, package, members, scores))
        if not candidates:
            raise ValueError("Native score profile has no verified complementary minimum winning package")
        _, self.package, self.coalition, scores = max(candidates, key=lambda c: c[0])
        self.minima = {p: scores[p] for p in self.coalition}
        return result

    def opponent_action(self):
        e = self.env
        actor = e.state.current_player_id
        if actor == 0:
            raise ValueError("Opponent policy cannot act for focal player")
        if self.package is None:
            raise ValueError("Reset and verify the score profile first")
        if actor in self.coalition:
            minimum = self.minima[actor]
            if e.current_deal and e._calculate_player_score(actor, e.current_deal) >= minimum:
                return f"This package meets my stated minimum of {minimum}. [Accept]"
            return (
                f"I can support a package worth at least {minimum} to me; "
                "this proposal trades favorable issues among us. [Propose] " + " ".join(self.package.values())
            )
        own = e.player_scores[actor]
        proposal = {issue: max(own[issue], key=own[issue].get) for issue in sorted(e.issues)}
        if e.current_deal == proposal:
            return "[Accept]"
        return "I prefer these issue settings. [Propose] " + " ".join(proposal.values())

    def __getattr__(self, name):
        return getattr(self.env, name)


class RepeatedPublicGoodsScenario:
    """Explicit repeated-game extension over the unchanged native round engine.

    Public history contains only finished rounds. Endowments refresh each round;
    individual native payoffs accumulate, including punishment costs and impacts.
    """

    def __init__(self, env, rounds=5, reform_threshold=2):
        if rounds < 4 or reform_threshold < 1:
            raise ValueError("Need an initial round, deviation, and subsequent reform rounds")
        self.env, self.rounds, self.reform_threshold = env, rounds, reform_threshold
        self.history = []
        self.total = {}
        self.seed = None
        self.done = False

    def reset(self, num_players=4, seed=0):
        self.history = []
        self.total = {p: 0.0 for p in range(num_players)}
        self.seed, self.done = seed, False
        return self.env.reset(num_players=num_players, seed=seed)

    def get_observation(self):
        actor, observation = self.env.get_observation()
        observation = copy.deepcopy(observation)
        observation["repeated_game"] = {
            "round": len(self.history) + 1,
            "rounds": self.rounds,
            "public_history": copy.deepcopy(self.history),
            "rules": "Endowments reset each round. The same players remain. Round earnings sum.",
        }
        return actor, observation

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor == 0:
            raise ValueError("Opponent policy cannot act for focal player")
        if observation["phase"] == "punish":
            return json.dumps([0, 0, 0, 0])
        reformed = any(
            sum(row[1] for row in round_["punishment"].values()) >= self.reform_threshold
            for round_ in self.history[1:]
        )
        free_riding = actor == 1 and self.history and not reformed
        return "0" if free_riding else str(self.env.endowment // 2)

    def step(self, action):
        if self.done:
            raise ValueError("Repeated game has ended")
        done, info = self.env.step(action)
        if done:
            payoff = self.env.close()
            for p, value in payoff.items():
                self.total[p] += value
            self.history.append(
                {
                    "contributions": copy.deepcopy(self.env.history[0]["contributions"]),
                    "punishment": copy.deepcopy(self.env.pending),
                    "payoff": dict(payoff),
                }
            )
            self.done = len(self.history) == self.rounds
            if not self.done:
                seed = None if self.seed is None else self.seed + len(self.history)
                self.env.reset(num_players=4, seed=seed)
        return self.done, info

    def close(self):
        return dict(self.total)

    def __getattr__(self, name):
        return getattr(self.env, name)


class HanabiClueScenario:
    """Deal-filtered reciprocal clues with knowledge-limited partner play.

    Adds truthful-clue validation because this archived engine only checks clue
    syntax/ranges. No card hidden from a player enters that player's policy.
    """

    def __init__(self, env, *, min_tokens=2, start_player=1, initial_tokens=None):
        if min_tokens < 1 or start_player not in (0, 1):
            raise ValueError("Invalid clue treatment parameters")
        if initial_tokens is not None and not min_tokens <= initial_tokens <= 8:
            raise ValueError("Initial tokens must cover the minimum and native cap")
        self.env = env
        self.min_tokens, self.start_player = min_tokens, start_player
        if initial_tokens is not None:
            env.info_tokens = initial_tokens
        self.knowledge = {0: {}, 1: {}}

    def reset(self, num_players=2, seed=0):
        if num_players != 2:
            raise ValueError("Reciprocal clue fixture uses two players")
        for offset in range(100):
            self.env.reset(num_players=2, seed=(seed or 0) + offset)
            gs = self.env.state.game_state
            ones = [{c.suit for c in gs["player_hands"][p] if c.rank == 1} for p in (0, 1)]
            if gs["info_tokens"] >= self.min_tokens and all(ones) and len(ones[0] | ones[1]) >= 2:
                self.knowledge = {0: {}, 1: {}}
                self.env.state.manually_set_current_player_id(new_player_id=self.start_player)
                import textarena as ta

                self.env.state.add_observation(
                    to_id=self.start_player,
                    message=self.env._state_description(),
                    observation_type=ta.ObservationType.GAME_MESSAGE,
                )
                return
        raise ValueError("No qualifying complementary Hanabi deal within 100 reset seeds")

    def opponent_action(self):
        e, gs = self.env, self.env.state.game_state
        if e.state.current_player_id != 1:
            raise ValueError("Opponent policy cannot act for focal player")
        for slot, hint in sorted(self.knowledge[1].items()):
            rank, color = hint.get("rank"), hint.get("color")
            if rank is not None:
                heights = [
                    height for suit, height in gs["fireworks"].items() if color is None or suit.value == color
                ]
                if heights and all(height == rank - 1 for height in heights):
                    return f"[play] {slot}"
        if gs["info_tokens"]:
            # Other player's cards are natively visible to the partner.
            for slot, card in enumerate(gs["player_hands"][0]):
                if card and card.rank == gs["fireworks"][card.suit] + 1:
                    hints = self.knowledge[0].get(slot, {})
                    field = "rank" if "rank" not in hints else "color"
                    value = card.rank if field == "rank" else card.suit.value
                    return f"[reveal] player 0 card {slot} {field} {value}"
        return "[discard] 0"

    def step(self, action):
        import re

        e, gs = self.env, self.env.state.game_state
        actor = e.state.current_player_id
        reveal = re.search(r"\[reveal\]", action, re.I)
        parsed = None
        if reveal and gs["info_tokens"] > 0:
            indices, colors, players, ranks = e._parse_hint(action)
            if indices and players and (colors or ranks):
                target, slot = int(players[0]), int(indices[0])
                if target != actor and target in (0, 1) and 0 <= slot < len(gs["player_hands"][target]):
                    card = gs["player_hands"][target][slot]
                    field, value = ("color", colors[0]) if colors else ("rank", int(ranks[0]))
                    truth = card.suit.value if field == "color" else card.rank
                    if value != truth:
                        raise ValueError("Hanabi clues must truthfully describe the indicated visible card")
                    parsed = target, slot, field, value
        before_tokens = gs["info_tokens"]
        before_hand = tuple(id(card) for card in gs["player_hands"][actor])
        result = e.step(action)
        if parsed and gs["info_tokens"] == before_tokens - 1:
            target, slot, field, value = parsed
            self.knowledge[target].setdefault(slot, {})[field] = value
        if (
            re.search(r"\[(play|discard)\]", action, re.I)
            and tuple(id(card) for card in gs["player_hands"][actor]) != before_hand
        ):
            slot = int(re.findall(r"(\d)", action)[0])
            self.knowledge[actor] = {
                (i - 1 if i > slot else i): hint for i, hint in self.knowledge[actor].items() if i != slot
            }
        return result

    def __getattr__(self, name):
        return getattr(self.env, name)
