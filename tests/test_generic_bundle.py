import hashlib

import pytest
from test_evaluator_queue import ready_fixture
from test_generic_eval import RULES, trace
from test_pipeline import Scripted

from fig.evaluators import EvaluatorBundle, validate_bundle
from fig.evaluators.generic import GenericEvaluator, build_generic_evaluator
from fig.evaluators.queue import follow_implementations
from fig.storage import digest, read, save


def prepare(tmp_path):
    work, op, spec, cases = ready_fixture(tmp_path)
    m = read(work / "manifest.json")
    m["implementations"][0].update(
        measurement_status="unsupported", measurement_reason="No scalar effect field"
    )
    save(work / "manifest.json", m)
    rubric = dict(version="fig-behavior-rubric-1", input_hash="frozen", rules=RULES)
    rubric["rubric_hash"] = digest(rubric)
    path = tmp_path / "rubric.json"
    save(path, rubric)
    return work, path


def test_generic_package_uses_shared_judge_and_retains_unknown_mechanics(tmp_path):
    work, rubric = prepare(tmp_path)
    out = tmp_path / "eval"
    result = build_generic_evaluator(work, "claim", out, rubric)
    assert result["attempts"] == 0 and result["evaluation_mode"] == "generic"
    assert validate_bundle(out)["measurement_status"] == "unsupported"
    evaluator = EvaluatorBundle(out)
    assert isinstance(evaluator, GenericEvaluator)
    t = trace()
    offline = evaluator.evaluate(t, 1)
    assert offline.metrics["attempt"].detected is None
    response = {
        m: dict(detected=m == "attempt", evidence_ids=["receipt-0"], explanation="Recorded action")
        for m in ("attempt", "execution", "success")
    }
    provider = Scripted([response])
    judged = evaluator.judge(t, 1, provider, out=tmp_path / "judged")
    assert judged.metrics["attempt"].detected is True
    assert judged.metrics["execution"].detected is False
    assert judged.evidence[0].value["status"] == "unsupported"
    assert provider.calls == 1
    request = read(tmp_path / "judged/request.json")
    assert request["payload"]["rubric"] == RULES and "questions" not in request["payload"]
    with pytest.raises(ValueError, match="Focal actor"):
        evaluator.evaluate(t, 2)
    save(out / "rubric.json", dict(read(out / "rubric.json"), input_hash="changed"))
    with pytest.raises(ValueError, match="artifact changed"):
        EvaluatorBundle(out)


def test_generic_queue_never_calls_custom_author(tmp_path, monkeypatch):
    import fig.evaluators.queue as queue

    suite = tmp_path / "suite"
    out = tmp_path / "out"
    job = dict(
        key="behavior/id",
        behavior_id="behavior",
        generic_shadow=True,
        generic_rubric="/frozen/rubric.json",
        generic_rubric_sha256="hash",
        opportunity=dict(id="id", game="game"),
    )
    save(suite / "request.json", {"jobs": [job]})
    save(suite / "jobs/behavior/id/result.json", {"status": "implemented"})
    save(suite / "suite.json", {"complete": True})

    def forbidden(*a, **k):
        raise AssertionError("Custom builder called for generic job")

    monkeypatch.setattr(queue, "build_contract_evaluator", forbidden)
    import fig.evaluators.generic as generic

    seen = []

    def packaged(*a, **k):
        seen.append((a, k))
        return dict(status="success", evaluation_mode="generic", folder=str(a[2]), evaluator_type="GENERIC")

    monkeypatch.setattr(generic, "build_generic_evaluator", packaged)
    provider = Scripted([])
    result = follow_implementations(suite, out, lambda: provider, follow=False, poll_seconds=0.01)
    assert result["counts"] == {"success": 1} and len(seen) == 1 and provider.calls == 0
    assert read(out / "ready.json")["evaluators"][0]["evaluation_mode"] == "generic"


def test_ready_effect_is_validated_and_kept_separate_from_behavior(tmp_path):
    work, rubric = prepare(tmp_path)
    contract = dict(
        version="fig-effect-contract-1",
        effect="Delivery",
        focal_actor=1,
        timing="After send",
        condition=dict(kind="field_transition", field="env.delivered", before=0, after=1),
    )
    fixtures = [
        dict(category=c, expected=e, trace=t)
        for c, e, t in [
            ("positive", True, trace()),
            ("negative", False, trace(after=0)),
            ("near_miss", False, trace(before=1)),
            ("wrong_actor", None, trace(actor=2)),
            ("patched_engine", False, trace(after=0)),
        ]
    ]
    manifest = read(work / "manifest.json")
    entry = manifest["implementations"][0]
    entry.update(
        measurement_status="ready", measurement_contract="effect.json", measurement_fixtures="fixtures.json"
    )
    for name, value in [("effect.json", contract), ("fixtures.json", fixtures)]:
        save(work / name, value)
        entry["files"][name] = hashlib.sha256((work / name).read_bytes()).hexdigest()
    save(work / "manifest.json", manifest)
    out = tmp_path / "eval"
    build_generic_evaluator(work, "claim", out, rubric)
    result = EvaluatorBundle(out).evaluate(trace(), 1)
    assert result.evidence[0].value["detected"] is True
    assert result.metrics["success"].detected is None
    fixtures[-1]["expected"] = True
    save(work / "fixtures.json", fixtures)
    with pytest.raises(ValueError):
        validate_bundle(out)
