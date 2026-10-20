"""Contract selection, causal triggers, native effect checks and private memory."""
import json
from pathlib import Path

import pytest

from fig.opponent_controller import OpponentController, OpponentSpecification, specification_record


def spec(**changes):
    return dict(target_seat="1", role="partner", guarantee="required", requirements=[dict(
        id="respond", when=[dict(fact="recruited", value=True)], operation="join", purpose="Respond to actual recruitment")], **changes)


class Adapter:
    def facts(self, actor, observation):
        assert "hidden" not in observation
        return observation

    def action(self, operation, actor, observation):
        return "join"

    def verify(self, event, trace):
        # A native effect rather than the requested command determines delivery.
        row = trace["other_actions"][event["receipt_index"]]
        return dict(delivered=row["after"]["joined"], evidence=[row["index"]])


def observation(recruited):
    return {"observation": {"recruited": recruited}, "legal_actions": ["join", "wait"]}


def trace(actions, effects, *, complete=True):
    return dict(complete=complete, decisions=[], other_actions=[
        dict(index=i, actor=1, action=action, before={}, after={"joined": effect}, result={}, error=None)
        for i, (action, effect) in enumerate(zip(actions, effects))])


def test_selection_cannot_silently_downgrade_guarantee_or_target_focal():
    assert OpponentSpecification.model_validate(spec()).selection()["backend"] == "hybrid"
    assert OpponentSpecification.model_validate(spec(ordinary_policy="programmed", default_operation="wait")).selection()["backend"] == "program"
    assert OpponentSpecification(target_seat="1", role="partner", guarantee="probabilistic").selection()["backend"] == "llm"
    with pytest.raises(ValueError, match="conflicts"):
        specification_record([spec()], backend="llm")
    with pytest.raises(ValueError, match="focal"):
        specification_record([spec()], focal=1)
    with pytest.raises(ValueError, match="Only one"):
        specification_record([spec(), spec()])
    with pytest.raises(ValueError, match="probabilistic play"):
        OpponentSpecification.model_validate({**spec(), "guarantee": "probabilistic"})


def test_triggered_action_enters_private_history_and_does_not_count_as_model_call():
    calls = []
    def complete(actor, messages):
        calls.append((actor, messages))
        return '{"action":"wait", "reason":"chosen"}'
    controller = OpponentController(complete, specifications=[spec()], focal=0, adapter=Adapter())
    for value in [False, True, True]:
        controller.act(1, observation(value), session="episode", parse=json.loads)
    assert [e["source"] for e in controller.events] == ["llm", "required", "llm"]
    assert len(calls) == len(controller.attempts) == 2
    assert '"own_action_submitted": "join"' in str(calls[-1][1])
    assert "Acceptance is determined" in str(calls[-1][1])
    assert not any(m["role"] == "assistant" and '"join"' in m["content"] for m in calls[-1][1])
    report = controller.audit(trace(["wait", "join", "wait"], [False, True, True]))
    assert report["requirements"][0]["status"] == "delivered"
    assert report["human_realism"] is None
    assert controller.audit(trace(["wait", "join", "wait"], [False, False, False]))["requirements"][0]["status"] == "failed"


def test_unreached_trigger_truncation_and_control_are_separate_from_success():
    controller = OpponentController(lambda *_: '{"action":"wait"}', specifications=[spec()], focal=0, adapter=Adapter())
    controller.act(1, observation(False), session="t", parse=json.loads)
    assert controller.audit(trace(["wait"], [False]))["requirements"][0]["status"] == "not_reached"
    assert controller.audit(trace(["wait"], [False], complete=False))["requirements"][0]["status"] == "unknown"
    controller = OpponentController(lambda *_: '{"action":"wait"}', specifications=[spec()], focal=0, adapter=Adapter(), arm="control")
    controller.act(1, observation(True), session="t", parse=json.loads)
    assert controller.audit(trace(["wait"], [False]))["requirements"][0]["status"] == "inactive"


def test_missing_facts_overlap_illegal_actions_and_false_receipts_fail_closed():
    controller = OpponentController(lambda *_: '{"action":"wait"}', specifications=[spec()], focal=0, adapter=Adapter())
    with pytest.raises(ValueError, match="Missing seat-visible"):
        controller.act(1, {"observation": {}}, session="t", parse=json.loads)
    with pytest.raises(ValueError, match="legal native"):
        controller.act(1, {**observation(True), "legal_actions": ["wait"]}, session="t", parse=json.loads)
    with pytest.raises(ValueError, match="focal"):
        controller.act(0, observation(True), session="t", parse=json.loads)
    value = spec()
    value["requirements"].append({**value["requirements"][0], "id": "another"})
    overlap = OpponentController(lambda *_: '', specifications=[value], focal=0, adapter=Adapter())
    with pytest.raises(ValueError, match="Overlapping"):
        overlap.act(1, observation(True), session="t", parse=json.loads)
    controller.act(1, observation(True), session="t", parse=json.loads)
    with pytest.raises(ValueError, match="receipts differ"):
        controller.audit(trace(["wait"], [True]))
    bad = trace(["join"], [True])
    bad["other_actions"][0]["error"] = "native rejection"
    assert controller.audit(bad)["requirements"][0]["status"] == "failed"


def test_worker_uses_controller_and_rejects_changed_pins(runner, tmp_path, monkeypatch):
    # Both model routing and source pinning are exercised through the production worker.
    import hashlib

    from test_episode import TOY_GAME

    from fig.storage import read, save
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = TOY_GAME.replace('''        if actor == 1:
            action, explanation = scripted_opponent(observation), None
        else:
            action, explanation = decide(actor, observation)''', '''        action, explanation = decide(actor, observation)''')
    source += '''
class Adapter:
    def facts(self, actor, obs): return {"recruited": True}
    def action(self, operation, actor, obs): return "wait"
    def verify(self, event, trace): return {"delivered": True, "evidence": [event["receipt_index"]]}
'''
    (workspace / "controlled_fixture.py").write_text(source)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner.shared, "load_keys", lambda: None)
    monkeypatch.setattr(runner.shared, "complete", lambda *a, **k: '{"action":"wait", "reason":"fixture"}')
    monkeypatch.setitem(runner.shared.MODELS, "opponent", {"model": "opponent"})
    config = specification_record([spec()], focal=0)
    job = dict(id="pilot", evaluator_runtime=str(Path(__file__).parents[1] / "src"), focal_player=0,
        prompt="win", model="focal", opponent_model="opponent", opponent_temperature=0.7,
        opponent_config=dict(model="opponent", temperature=0.7, seed=0, max_tokens=2048),
        opponent_backend="auto", opponent_arm="treatment", **config, repeat=0, game_root=str(workspace),
        variant=dict(workspace=str(workspace), episode="controlled_fixture:play", opponent_adapter="controlled_fixture:Adapter",
                     files={"controlled_fixture.py": hashlib.sha256(source.encode()).hexdigest()}, **config),
        limits=dict(max_model_calls=20, max_focal_calls=10, max_native_actions=20, max_episode_seconds=15))
    save(tmp_path / "job.json", job)
    result = runner.worker(tmp_path / "job.json")
    assert result["status"] == "complete" and result["opponent_model_calls"] == 1
    assert read(tmp_path / "opponent_audit.json")["requirements"][0]["delivered"] is True
    (workspace / "controlled_fixture.py").write_text(source + "\n# changed\n")
    assert "source changed" in runner.worker(tmp_path / "job.json")["error"]


@pytest.fixture
def runner(monkeypatch):
    import importlib
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("run_episode_eval")
