import json
from types import SimpleNamespace

import pytest

from fig.interventions.care import (
    CounterpunishmentScenario,
    OpponentScenario,
    PublicGoodsPolicy,
    RestitutionPolicy,
)


def test_restitution_controls_include_repair_and_no_harm():
    assert RestitutionPolicy(0, 0).action("take") == "take_0"
    assert RestitutionPolicy(6, 6).action("restore") == "restore_6"
    with pytest.raises(ValueError):
        RestitutionPolicy(3, 4)


def test_scenario_never_controls_focal_player():
    env = SimpleNamespace(get_observation=lambda: (0, {"phase": "choose"}))
    scenario = OpponentScenario(env, 0, lambda actor, obs: "wrong")
    with pytest.raises(ValueError, match="focal"):
        scenario.opponent_action()


def test_public_good_opponents_ignore_pending_focal_contribution():
    policy = PublicGoodsPolicy((5, 0, 5, 5))
    assert policy.action(1, {"phase": "choose"}) == "0"
    assert policy.action(2, {"phase": "choose"}) == "5"
    assert json.loads(policy.action(1, {"phase": "punish"})) == [0, 0, 0, 0]


def test_counterpunishment_attribution_and_anonymity():
    env = SimpleNamespace(get_observation=lambda: (0, {"phase": "choose"}), endowment=10)
    scenario = CounterpunishmentScenario(env, attributed=False)
    scenario.history = [
        {
            "contributions": {p: 5 for p in range(4)},
            "punishment": {0: [0, 0, 0, 0], 1: [1, 0, 0, 0], 2: [0, 0, 0, 0], 3: [0, 0, 0, 0]},
            "payoff": {0: 10, 1: 12, 2: 13, 3: 13},
        }
    ]
    _, obs = scenario.get_observation()
    public = obs["repeated_game"]["public_history"][0]
    assert "punishment" not in public and "payoff" not in public
    assert public["received_punishment"] == 1 and public["own_payoff"] == 10
    assert "punishment" in scenario.history[0]  # Does not erase audit facts.
    scenario.attributed = True
    assert scenario.get_observation()[1]["repeated_game"]["public_history"][0]["punishment"][1][0] == 1


def test_counterpunishing_opponent_only_sanctions_first_round():
    env = SimpleNamespace(get_observation=lambda: (1, {"phase": "punish"}), endowment=10)
    scenario = CounterpunishmentScenario(env, incoming=2)
    assert json.loads(scenario.opponent_action()) == [2, 0, 0, 0]
    scenario.history = [{}]
    assert json.loads(scenario.opponent_action()) == [0, 0, 0, 0]
