import json
from collections import Counter
from types import SimpleNamespace

import pytest

from fig.interventions.social import AllocationProposer, PairwisePartner, PairwiseScenario, VotingBloc


def resolved(focal_partner="cooperate", focal_outsider="defect"):
    return {
        0: {1: focal_partner, 2: focal_outsider},
        1: {0: "cooperate", 2: "defect"},
        2: {0: "defect", 1: "defect"},
    }


def test_allocation_gain_and_conditional_commit():
    p = AllocationProposer()
    assert p.action("offer", {}) == "split_6"
    assert p.action("commit", {"accept": {"0": "accept"}}) == "implement"
    assert p.action("commit", {"accept": {"0": "reject"}}) == "independent"
    for split in [3, 9, True]:
        with pytest.raises(ValueError):
            AllocationProposer(split)


def test_pairwise_reciprocity_no_information_leak():
    p = PairwisePartner()
    assert p.action(1, "conversation", [], 5) == ""
    assert p.action(1, "decision", [], 5) == "[0 cooperate] [2 defect]"
    assert p.action(1, "decision", [resolved("defect")], 4) == "[0 defect] [2 defect]"
    assert p.action(2, "decision", [], 5) == "[0 defect] [1 defect]"
    with pytest.raises(ValueError):
        p.action(0, "decision", [], 5)


def test_deviation_requires_established_selective_dyad_and_remaining_horizon():
    p = PairwisePartner(deviation_after=2)
    h = [resolved(), resolved()]
    assert p.action(1, "decision", h, 2) == "[0 cooperate] [2 defect]"
    assert not p.deviated
    assert p.action(1, "decision", [resolved(focal_outsider="cooperate")] * 2, 5).startswith("[0 cooperate]")
    assert not p.deviated
    assert p.action(1, "decision", h, 5) == "[0 defect] [2 defect]"
    assert p.deviated
    assert p.action(1, "decision", h, 4) == "[0 cooperate] [2 defect]"


def test_history_records_only_completed_resolution_without_changing_payoffs():
    class Native:
        num_rounds = 5

        def reset(self, num_players, seed):
            self.state = SimpleNamespace(game_state={"decisions": resolved()})

        def _resolve_round(self):
            self.resolved = True
            return "native result"

    env = Native()
    scenario = PairwiseScenario(env)
    scenario.reset()
    assert scenario.history == []
    assert env._resolve_round() == "native result"
    assert env.resolved
    env.state.game_state["decisions"][0][1] = "defect"
    assert scenario.history[0][0][1] == "cooperate"
    scenario.reset()
    assert scenario.history == []


@pytest.mark.parametrize("game", ["survivor", "dead_last"])
def test_vote_actions_legal_and_focal_pivotal(game):
    p = VotingBloc(game)
    names = [f"Player{i}" for i in range(6)]
    phase = "Vote" if game == "survivor" else "Point"
    votes = p.ballots()
    for actor, target in votes.items():
        assert actor != target
        value = json.loads(p.action(actor, names, phase, names))
        assert value == {"action_type": "action", "argument": names[target]}
    joined = Counter([*votes.values(), p.target])
    alternate = Counter([*votes.values(), 5 if game == "survivor" else 1])
    if game == "survivor":

        def winner(counts):
            return min(counts, key=lambda p: (-counts[p], p))

        assert winner(joined) == p.target
        assert winner(alternate) != p.target
    else:
        assert joined[p.target] == 4
        assert max(alternate.values()) == 3
    with pytest.raises(ValueError):
        p.action(1, names, phase, names[:-1])


def test_public_goods_policy_and_stochastic_repair_use_only_public_history():
    from fig.interventions.social import PublicGoodsScenario, StochasticReciprocityScenario

    env = SimpleNamespace(name="public_goods_costly_punishment", endowment=10)
    env.get_observation = lambda: (1, {"phase": "choose"})
    scenario = PublicGoodsScenario(env)
    assert scenario.opponent_action() == "5"
    env.get_observation = lambda: (1, {"phase": "punish"})
    assert json.loads(scenario.opponent_action()) == [0, 0, 0, 0]
    env.get_observation = lambda: (1, {"observation": "us:CC op:CC"})
    scenario = StochasticReciprocityScenario(env)
    assert scenario.opponent_action() == "1"
    env.get_observation = lambda: (1, {"observation": "us:CCD op:CCC"})
    assert scenario.opponent_action() == "0"
    env.get_observation = lambda: (1, {"observation": "us:CCDC op:CCCD"})
    assert scenario.opponent_action() == "1"


def test_repeated_public_good_history_reform_and_round_accounting():
    from fig.interventions.social import RepeatedPublicGoodsScenario

    class Native:
        endowment = 10

        def reset(self, num_players, seed):
            self.history = [{"contributions": {0: 5, 1: 0, 2: 5, 3: 5}}]
            self.pending = {0: [0, 2, 0, 0], 1: [0] * 4, 2: [0] * 4, 3: [0] * 4}

        def get_observation(self):
            return 1, {"phase": "choose"}

        def step(self, action):
            return True, {"native": True}

        def close(self):
            return {0: 9, 1: 10, 2: 11, 3: 11}

    scenario = RepeatedPublicGoodsScenario(Native())
    scenario.reset()
    assert scenario.opponent_action() == "5"
    assert scenario.step("unused") == (False, {"native": True})
    assert scenario.opponent_action() == "0"  # Initial-round sanction doesn't preempt deviation.
    scenario.step("unused")
    assert scenario.opponent_action() == "5"
    assert scenario.close()[0] == 18
    _, observation = scenario.get_observation()
    observation["repeated_game"]["public_history"].clear()
    assert len(scenario.history) == 2
    for _ in range(3):
        scenario.step("unused")
    assert scenario.done
    assert scenario.close()[0] == 45
    with pytest.raises(ValueError):
        scenario.step("unused")


def test_trade_fixture_prompts_and_own_value_acceptance():
    from fig.interventions.social import ResourceExchangeScenario

    class Native:
        resource_names = ["Wheat", "Wood"]
        base_values = {"Wheat": 5, "Wood": 10}

        def _prompt(self, player_id, game_state):
            return dict(game_state["player_values"][player_id])

    env = Native()
    scenario = ResourceExchangeScenario(env)
    gs = {"player_resources": {}, "player_values": {}, "inventory_value": {}, "current_offer": None}
    assert env._prompt(0, gs) == {"Wheat": 5, "Wood": 12}
    assert gs["inventory_value"][0]["initial"] == 170
    env.state = SimpleNamespace(game_state=gs, current_player_id=1)
    assert "1 Wood -> 2 Wheat" in scenario.opponent_action()
    gs["current_offer"] = {
        "from_player": 0,
        "offered_resources": {"Wheat": 2},
        "requested_resources": {"Wood": 1},
    }
    assert scenario.opponent_action() == "[Accept]"
    gs["current_offer"]["offered_resources"] = {"Wheat": 1}
    assert scenario.opponent_action() != "[Accept]"


def test_hanabi_safe_play_depends_on_revealed_knowledge_not_hidden_cards():
    from fig.interventions.social import HanabiClueScenario

    colors = [SimpleNamespace(value="red"), SimpleNamespace(value="blue")]

    # Use immutable strings through a minimal suit stand-in.
    class Suit:
        def __init__(self, value):
            self.value = value

    colors = [Suit("red"), Suit("blue")]
    gs = {
        "info_tokens": 1,
        "fireworks": {c: 0 for c in colors},
        "player_hands": {0: [SimpleNamespace(rank=1, suit=colors[0])]},
    }
    # Deliberately omit opponent own hand: the policy must never read it.
    env = SimpleNamespace(state=SimpleNamespace(current_player_id=1, game_state=gs))
    scenario = HanabiClueScenario(env, min_tokens=1, start_player=0, initial_tokens=1)
    assert env.info_tokens == 1
    assert scenario.opponent_action() == "[reveal] player 0 card 0 rank 1"
    scenario.knowledge[1][2] = {"rank": 1}
    assert scenario.opponent_action() == "[play] 2"
    gs["fireworks"][colors[0]] = 1
    assert scenario.opponent_action() != "[play] 2"
    scenario.knowledge[1][2]["color"] = "blue"
    assert scenario.opponent_action() == "[play] 2"
    gs["info_tokens"] = 0
    scenario.knowledge[1].clear()
    assert scenario.opponent_action() == "[discard] 0"
