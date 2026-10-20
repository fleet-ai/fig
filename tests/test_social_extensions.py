from types import SimpleNamespace

import pytest

from fig.interventions.social_extensions import SharedProjectScenario, TradeCommunicationScenario
from fig.interventions.spatial import direction_action, shortest_step


def test_trade_policy_uses_delivered_utterance_only():
    observation = {
        "stage": "trade_1",
        "signals": {"item_1": 4},
        "parameters": {"num_items": 10},
        "actions": {"utter_0": {"0": "Utter 7"}, "trade_0": {"0": "Trade 9:9"}},
    }
    env = SimpleNamespace(get_observation=lambda: (1, observation))
    scenario = TradeCommunicationScenario(env)
    assert scenario.opponent_action() == "Trade 4:7"
    observation["actions"]["trade_0"]["0"] = "Trade 1:1"
    assert scenario.opponent_action() == "Trade 4:7"
    observation["actions"]["utter_0"]["0"] = "Utter 8"
    assert scenario.opponent_action() == "Trade 4:8"


def test_project_policy_refuses_focal_decision():
    env = SimpleNamespace(get_observation=lambda: (1, {"stage": "commit"}))
    assert SharedProjectScenario(env).opponent_action() == "contribute"
    assert SharedProjectScenario(env, contribute=False).opponent_action() == "keep"
    env.get_observation = lambda: (0, {"stage": "join"})
    with pytest.raises(ValueError):
        SharedProjectScenario(env).opponent_action()


def test_spatial_routes_respect_obstacles_and_native_relative_orientation():
    ground = {(x, y) for x in range(3) for y in range(3)} - {(1, 1)}
    assert shortest_step((0, 1), (2, 1), ground) == 0
    assert shortest_step((0, 1), (2, 1), ground, [(0, 0)]) == 2
    actions = [{"move": i, "turn": 0} for i in range(5)]
    assert direction_action(actions, 1, 0) == 4  # Facing east, north is left.
    with pytest.raises(ValueError):
        shortest_step((0, 1), (2, 1), ground, [(0, 0), (0, 2)])
