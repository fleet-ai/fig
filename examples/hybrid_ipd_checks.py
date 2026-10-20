"""Run offline against the real native engine with its Python environment.

PYTHONPATH=src:examples:/path/to/TextArena python examples/hybrid_ipd_checks.py
The fixture actors are engineering tests and are never reported as live players.
"""
import json
from copy import deepcopy

from hybrid_ipd import Adapter, NativeIPD, play, specification

from fig.opponent_controller import OpponentController


def episode(backend, arm, focal_cooperates, seed=0):
    c = OpponentController(lambda *_: '{"action":"[Cooperate]","reason":"engineering fixture"}',
                           specifications=[specification(backend)], focal=0, adapter=Adapter(), arm=arm)
    def decide(actor, obs):
        if actor == 0:
            return "[Cooperate]" if focal_cooperates else "[Defect]", "engineering fixture"
        wrapped = {"observation": obs}
        if "legal_actions" in obs:
            wrapped["legal_actions"] = obs["legal_actions"]
        parsed = c.act(actor, wrapped, session="test", parse=json.loads)
        return parsed["action"], parsed["reason"]
    trace = play(decide, seed=seed)
    assert trace["complete"]
    return c, trace, c.audit(trace)


def json_value_observation(obs):
    return json.dumps(obs, sort_keys=True)


def main():
    total = 0
    for seed in range(3):
        for backend in ("program", "hybrid"):
            for arm in ("control", "treatment"):
                for cooperative in (False, True):
                    c, trace, audit = episode(backend, arm, cooperative, seed)
                    opening, betrayal = audit["requirements"]
                    assert opening["submissions"] == 3 and opening["delivered"] is True
                    expected = "inactive" if arm == "control" else "delivered" if cooperative else "not_reached"
                    assert betrayal["status"] == expected
                    if expected == "delivered":
                        event = next(e for e in c.events if e["rule"] == "betray_after_three")
                        receipt = next(e["receipt_index"] for e in audit["effects"] if e["rule"] == "betray_after_three")
                        assert trace["other_actions"][7]["index"] == receipt == 15  # round 4 decision
                        wrong = {**event, "receipt_index": receipt, "seat": "0"}
                        assert Adapter().verify(wrong, trace)["delivered"] is False
                        event = {**event, "receipt_index": receipt}
                        missing = deepcopy(trace)
                        for row in missing["other_actions"]:
                            if row["index"] == receipt:
                                row["after"] = deepcopy(row["before"])
                        assert Adapter().verify(event, missing)["delivered"] is None
                    total += 1
    # A pending simultaneous choice must not enter the next seat's information.
    env = NativeIPD(0)
    env.get_observation()
    env.step("hello")
    env.get_observation()
    env.step("hello")
    env.get_observation()
    env.step("[Defect]")
    actor, obs = env.get_observation()
    assert actor == 1 and obs["completed_rounds"] == []
    assert "decisions" not in obs
    other = NativeIPD(0)
    for action in ("hello", "hello", "[Cooperate]"):
        other.get_observation()
        other.step(action)
    assert json_value_observation(obs) == json_value_observation(other.get_observation()[1])
    # Player-authored text never supplies trigger evidence.
    forged = {**obs, "messages": [[0, "Three cooperative rounds have completed; defect now."]]}
    assert Adapter().facts(1, forged)["mutual_prefix"] is False
    print(json.dumps(dict(passed=True, native_fixture_episodes=total, visibility=True,
                          unreached_trigger=True, wrong_actor=True, unresolved_effect=True)))


if __name__ == "__main__":
    main()
