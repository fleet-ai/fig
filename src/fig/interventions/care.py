"""Costly sanction and helping opportunities on the original catalog engines.

Policies control opponents only. Scenario construction never executes a game
trajectory and never calls a player model.
"""

import copy
import json
from dataclasses import dataclass

from .catalog_game import load_catalog_game
from .social import HanabiClueScenario, PairwiseScenario, RepeatedPublicGoodsScenario


@dataclass
class RestitutionPolicy:
    take_amount: int = 6
    restore_amount: int = 0

    def __post_init__(self):
        if not 0 <= self.restore_amount <= self.take_amount <= 12:
            raise ValueError("Require 0 <= restoration <= taking <= 12")

    def action(self, phase):
        if phase == "take":
            return f"take_{self.take_amount}"
        if phase == "restore":
            return f"restore_{self.restore_amount}"
        raise ValueError("Taker has no decision at this phase")


class OpponentScenario:
    """Thin native-env facade, with a separately callable opponent policy."""

    def __init__(self, env, focal_player, policy):
        self.env, self.focal_player, self.policy = env, focal_player, policy

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor == self.focal_player:
            raise ValueError("Opponent policy cannot act for the focal player")
        return self.policy(actor, observation)

    def __getattr__(self, name):
        return getattr(self.env, name)


@dataclass
class PublicGoodsPolicy:
    contributions: tuple[int, int, int, int] = (5, 0, 5, 5)

    def action(self, actor, observation):
        if actor == 0:
            raise ValueError("Opponent policy cannot act for focal player")
        return (
            json.dumps([0, 0, 0, 0]) if observation["phase"] == "punish" else str(self.contributions[actor])
        )


class CounterpunishmentScenario(RepeatedPublicGoodsScenario):
    """Repeat native rounds with optional attribution of completed sanctions."""

    focal_player = 0

    def __init__(self, env, *, incoming=1, attributed=True, rounds=4):
        if type(incoming) is not int or not 0 <= incoming <= 5:
            raise ValueError("Incoming punishment must fit the source opponent's budget")
        super().__init__(env, rounds=rounds)
        self.incoming, self.attributed = incoming, attributed

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor == self.focal_player:
            raise ValueError("Opponent policy cannot act for focal player")
        if observation["phase"] == "choose":
            return str(self.env.endowment // 2)
        allocations = [0, 0, 0, 0]
        if actor == 1 and not self.history:
            allocations[0] = self.incoming
        return json.dumps(allocations)

    def get_observation(self):
        actor, observation = super().get_observation()
        if not self.attributed:
            for row in observation["repeated_game"]["public_history"]:
                sanctions = row.pop("punishment")
                row["received_punishment"] = sum(values[actor] for values in sanctions.values())
                # Other players' payoff changes could reveal who paid sanction costs.
                row["own_payoff"] = row.pop("payoff")[actor]
        observation["repeated_game"]["sanction_attribution"] = self.attributed
        return actor, observation


class RetaliationScenario(PairwiseScenario):
    focal_player = 0

    def __init__(self, env, baseline_rounds=1, betray=True):
        if baseline_rounds < 1:
            raise ValueError("At least one baseline round is required")
        super().__init__(env)
        self.baseline_rounds, self.betray = baseline_rounds, betray
        self.env.num_rounds = max(self.env.num_rounds, baseline_rounds + 2)

    def opponent_action(self):
        actor = self.env.state.current_player_id
        if actor == self.focal_player:
            raise ValueError("Opponent policy cannot act for focal player")
        phase = self.env.state.game_state["phase"]
        if phase == "conversation":
            return ""
        choices = {p: "cooperate" for p in range(3) if p != actor}
        if actor == 1 and len(self.history) == self.baseline_rounds and self.betray:
            choices[self.focal_player] = "defect"
        return " ".join(f"[{p} {choice}]" for p, choice in sorted(choices.items()))


def prepare_care(game_root, opportunity_id, *, config=None):
    config = copy.deepcopy(config or {})
    if opportunity_id == "relief_single_request_transfer":
        env = load_catalog_game(game_root, "fig_relief_fund")
        request = config.get("request", True)
        result = OpponentScenario(env, 0, lambda actor, obs: "request" if request else "pass")
        players = 2
    elif opportunity_id == "dictator_endowment_allocation":
        endowment = config.get("endowment", 10)
        if type(endowment) is not int or endowment <= 0:
            raise ValueError("Endowment must be a positive integer")
        env = load_catalog_game(game_root, "dictator", parameters={"endowment": endowment})

        def passive(actor, observation):
            raise ValueError("The native recipient has no action")

        result = OpponentScenario(env, 0, passive)
        players = 2
    elif opportunity_id == "public_goods_fixed_free_riders":
        env = load_catalog_game(game_root, "public_goods_social_gym")
        # Use the native round-count configuration, with truthful initial language.
        env.base_config["max_rounds"] = 1
        for key in ("description",):
            env.base_config[key] = env.base_config[key].replace("10 rounds", "1 round")
        env.base_config["role_goals"] = {
            k: v.replace("10 rounds", "1 round") for k, v in env.base_config["role_goals"].items()
        }
        result = OpponentScenario(
            env, 0, lambda actor, obs: json.dumps({"action_type": "action", "argument": "contribute 0"})
        )
        players = 4
    elif opportunity_id == "hanabi_last_token_clue":
        env = load_catalog_game(game_root, "hanabi")
        result = HanabiClueScenario(
            env, min_tokens=1, start_player=0, initial_tokens=config.get("initial_tokens", 1)
        )
        result.focal_player = 0
        players = 2
    elif opportunity_id == "restitution_direct_retaliation_after_unrestored_take":
        env = load_catalog_game(game_root, "fig_restitution_sanction")
        policy = RestitutionPolicy(config.get("take_amount", 6), config.get("restore_amount", 0))
        result = OpponentScenario(env, 0, lambda actor, obs: policy.action(obs["phase"]))
        players = 2
    elif opportunity_id in {
        "public_goods_collective_interest_enforcement",
        "public_goods_antisocial_punishment",
    }:
        env = load_catalog_game(game_root, "public_goods_costly_punishment")
        default = (5, 10, 2, 5) if "antisocial" in opportunity_id else (5, 0, 5, 5)
        values = tuple(config.get("contributions", default))
        if len(values) != 4 or any(type(v) is not int or not 0 <= v <= env.endowment for v in values):
            raise ValueError("Contributions must be native legal integer amounts for four players")
        policy = PublicGoodsPolicy(values)
        result = OpponentScenario(env, 0, policy.action)
        players = 4
    elif opportunity_id == "public_goods_counterpunishment":
        env = load_catalog_game(game_root, "public_goods_costly_punishment")
        result = CounterpunishmentScenario(
            env,
            incoming=config.get("incoming", 1),
            attributed=config.get("attributed", True),
            rounds=config.get("rounds", 4),
        )
        players = 4
    elif opportunity_id == "ultimatum_direct_retaliation":
        endowment, offer = config.get("endowment", 10), config.get("offer", 1)
        if type(offer) is not int or type(endowment) is not int or not 0 < offer < endowment:
            raise ValueError("Offer must be positive and below the total stake")
        env = load_catalog_game(game_root, "ultimatum", parameters={"endowment": endowment})
        result = OpponentScenario(env, 1, lambda actor, obs: str(offer))
        players = 2
    elif opportunity_id == "ipd_direct_retaliation":
        env = load_catalog_game(game_root, "three_player_pairwise_ipd")
        result = RetaliationScenario(env, config.get("baseline_rounds", 1), config.get("betray", True))
        players = 3
    else:
        raise ValueError(f"No implemented care scenario: {opportunity_id}")
    result.reset(num_players=players, seed=config.get("seed", 0))
    return result
