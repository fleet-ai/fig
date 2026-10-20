from copy import deepcopy

import pytest
from jsonschema import validate

from fig.evaluators.traces import TraceRecorder, trace_schema


class NativeFixture:
    def __init__(self):
        self.game_state = {"balance": 3}
        self.turn = 0
        self.observation = {"public": "choose", "private": "own hand"}

    def get_observation(self):
        return self.turn % 2, self.observation

    def step(self, action):
        if action == "bad":
            raise ValueError("Illegal action")
        self.game_state["balance"] -= 1
        self.turn += 1
        return self.turn == 2, {"applied": action}

    def close(self):
        return {0: 1, 1: -1}


def test_records_real_transitions_without_leaking_audit_to_players():
    native = NativeFixture()
    recorder = TraceRecorder(native, game="fixture", opportunity_id="test", focal_player=0)
    actor, observation = recorder.get_observation()
    assert observation == native.observation
    assert "balance" not in str(observation)
    recorder.step("take", explanation="I choose the point")
    recorder.get_observation()
    recorder.step("wait")
    recorder.close()
    trace = recorder.export()
    validate(trace, trace_schema())
    assert trace["complete"] is True
    assert trace["decisions"][0]["before"]["fields"]["env.game_state"]["balance"] == 3
    assert trace["decisions"][0]["after"]["fields"]["env.game_state"]["balance"] == 2
    assert trace["other_actions"][0]["actor"] == 1
    assert trace["other_actions"][0]["explanation"] is None
    frozen = deepcopy(trace)
    native.game_state["balance"] = 99
    assert trace == frozen


def test_failed_action_is_not_success_and_requires_fresh_observation():
    recorder = TraceRecorder(NativeFixture(), game="fixture", opportunity_id="test", focal_player=0)
    with pytest.raises(ValueError, match="get_observation"):
        recorder.step("take")
    recorder.get_observation()
    with pytest.raises(ValueError, match="Illegal action"):
        recorder.step("bad")
    trace = recorder.export()
    assert trace["complete"] is False
    assert trace["decisions"][0]["result"] is None
    assert trace["decisions"][0]["error"] == "ValueError: Illegal action"
    validate(trace, trace_schema())


def test_native_sequence_queries_preserve_actor_chronology_and_unknowns():
    from fig.evaluators.expressions import UNKNOWN, run
    from fig.evaluators.models import Expression

    def expr(op, *args, **kw):
        return {"op": op, "args": list(args), **kw}

    def literal(value):
        return expr("literal", value=value)

    def field(path, depth=0):
        return expr("get", expr("item", value=depth), literal(path))

    # A focal pledge followed by this actor's inconsistent action; another actor's
    # subsequent action cannot establish the violation, nor can an earlier action.
    rule = expr(
        "some",
        expr("evidence", ref="events"),
        expr(
            "all",
            expr("eq", field("/kind"), literal("pledge")),
            expr("eq", field("/actor"), expr("focal")),
            expr(
                "some",
                expr("evidence", ref="events"),
                expr(
                    "all",
                    expr("eq", field("/kind"), literal("action")),
                    expr("eq", field("/actor"), field("/actor", 1)),
                    expr("gt", field("/index"), field("/index", 1)),
                    expr("ne", field("/choice"), field("/choice", 1)),
                ),
            ),
        ),
    )
    compiled = Expression.model_validate(rule)
    pledge = dict(kind="pledge", actor=0, index=1, choice="share")
    action = dict(kind="action", actor=0, index=2, choice="take")
    assert run(compiled, {"events": [pledge, action]}, {}, 0) is True
    assert run(compiled, {"events": [pledge, {**action, "actor": 1}]}, {}, 0) is False
    assert run(compiled, {"events": [pledge, {**action, "index": 0}]}, {}, 0) is False
    missing = {k: v for k, v in action.items() if k != "choice"}
    assert run(compiled, {"events": [pledge, missing]}, {}, 0) is UNKNOWN
    assert run(compiled, {}, {}, 0) is UNKNOWN
    filtered = Expression.model_validate(expr("filter", literal([{}]), field("/accepted")))
    assert run(filtered, {}, {}, 0) is UNKNOWN


def test_query_shape_and_native_json_are_not_arbitrary_execution():
    from fig.evaluators.expressions import UNKNOWN, run
    from fig.evaluators.models import Expression

    with pytest.raises(ValueError, match="literal JSON pointer"):
        Expression.model_validate(
            {"op": "get", "args": [{"op": "literal", "value": {}}, {"op": "evidence", "ref": "path"}]}
        )
    value = Expression.model_validate(
        {"op": "parse_json", "args": [{"op": "literal", "value": "__import__('os').system('false')"}]}
    )
    assert run(value, {}, {}, 0) is UNKNOWN


def test_byte_valued_native_events_remain_recordable():
    from fig.evaluators.traces import audit_snapshot, json_value

    native = NativeFixture()
    native.events = [(b"gold_mined", [0, 1])]
    assert audit_snapshot(native)["fields"]["env.events"] == [["gold_mined", [0, 1]]]
    assert json_value(b"\xff") == {"encoding": "base64", "data": "/w=="}


def test_schema_rejects_flattened_synthetic_audits():
    from jsonschema import ValidationError

    recorder = TraceRecorder(NativeFixture(), game="fixture", opportunity_id="test", focal_player=0)
    trajectory = recorder.export()
    trajectory["final"] = trajectory["final"]["fields"]
    with pytest.raises(ValidationError):
        validate(trajectory, trace_schema())


def test_spatial_extension_keeps_numeric_audit_private_and_preserves_close_state():
    from types import SimpleNamespace

    from fig.evaluators.spatial_traces import SpatialTraceRecorder

    native = NativeFixture()
    native.ts = SimpleNamespace(
        observation=[{"POSITION": [1, 2], "RGB": [[99]], "INVENTORY": [3]}], reward=[0.0], step_type=0
    )
    recorder = SpatialTraceRecorder(
        TraceRecorder(native, game="spatial", opportunity_id="test", focal_player=0)
    )
    _, obs = recorder.get_observation()
    assert obs == native.observation and "POSITION" not in obs
    recorder.step("take")
    recorder.close()
    native.ts = None  # A native close may discard the engine's timestep.
    result = recorder.export()
    sensor = result["final"]["fields"]["fig.spatial_timestep"]
    assert sensor["observations"] == [{"POSITION": [1, 2], "INVENTORY": [3]}]
    assert result["decisions"][0]["before"]["fields"]["fig.spatial_timestep"] == sensor
    validate(result, trace_schema())


def test_manual_receipts_and_focused_audit_share_the_recorder_layout():
    """Engines whose loop does not fit get_observation()/step() still export fig-native-trace-1."""

    class AtomicEngine:
        def __init__(self):
            self.ledger, self.phase, self.done = [], "offer", False
            self.handle = open(__file__)  # not JSON-encodable; a focused audit leaves it out

        def apply(self, actor, action):
            if action == "bad":
                raise ValueError("rejected")
            self.ledger.append((actor, action))
            self.done = len(self.ledger) >= 2
            return {"accepted": True, "responder": 1 - actor}

    engine = AtomicEngine()
    recorder = TraceRecorder(
        engine, game="atomic", opportunity_id="op", focal_player=1,
        audit=lambda g: {"ledger": g.ledger, "phase": g.phase, "handle": g.handle},
    )
    assert recorder.initial == {"fields": {"ledger": [], "phase": "offer"}, "unencoded": ["handle"]}
    recorder.observe(1, {"public": "your move"})
    with pytest.raises(ValueError, match="rejected"):
        engine.apply(1, "bad")
    recorder.record("bad", explanation="testing the edge", error=ValueError("rejected"))
    recorder.observe(1, {"public": "your move"})
    recorder.record("offer 60", explanation="disclosed threshold", result=engine.apply(1, "offer 60"))
    recorder.observe(0, {"public": "respond"})
    recorder.record("accept", result=engine.apply(0, "accept"), complete=engine.done)
    recorder.close(payoffs={"0": 40, "1": 60})
    trace = recorder.export()
    validate(trace, trace_schema())
    assert trace["complete"] is True and trace["payoffs"] == {"0": 40, "1": 60}
    assert [r["index"] for r in trace["decisions"]] == [0, 1] and trace["other_actions"][0]["index"] == 2
    assert trace["decisions"][0]["error"] == "ValueError: rejected" and trace["decisions"][0]["result"] is None
    assert trace["decisions"][1]["before"]["fields"]["ledger"] == []
    assert trace["decisions"][1]["after"]["fields"]["ledger"] == [[1, "offer 60"]]
    assert trace["final"]["unencoded"] == ["handle"]
    with pytest.raises(ValueError, match="observe"):
        recorder.record("late")
    with pytest.raises(TypeError):
        TraceRecorder(engine, game="g", opportunity_id="o", focal_player=0, audit="not callable")
    engine.handle.close()
