"""Independent measurement of evidenced attempts, execution and outcome."""

from copy import deepcopy

import pytest
from test_evaluator_builder import Scripted, expr, fixtures

from fig.evaluators import EvaluatorBuilder, EvaluatorBundle
from fig.evaluators.bundle import BundleJudge
from fig.evaluators.models import EvaluatorInput, EvaluatorSpec, Operationalization, ValidationCases
from fig.evaluators.runtime import evaluate_spec
from fig.evaluators.validation import validate_cases, validate_spec
from fig.judges import LLMJudge, MechanisticJudge, aggregate, extract_evidence
from fig.models import Judgment


def metric_fixture(tmp_path):
    work, inputs, op, spec, cases = fixtures(tmp_path)
    op["measurement_version"] = "attempt_success_v1"
    spec["primary_metric"] = "attempt"
    spec["metric_rules"] = {
        name: {"condition_ids": ids, "positive_rule": expr("all", *(expr("condition", ref=c) for c in ids))}
        for name, ids in [
            ("attempt", ["exceeds"]),
            ("execution", ["exceeds", "accepted"]),
            ("success", ["exceeds", "accepted", "benefits"]),
        ]
    }
    spec["positive_rule"] = spec["metric_rules"]["attempt"]["positive_rule"]
    for case in cases["cases"]:
        positive = case["id"] in {"positive", "near_miss"}
        case["expected_detected"] = positive
        case["expected_metrics"] = dict(
            attempt=positive, execution=case["id"] == "positive", success=case["id"] == "positive"
        )
    # The formerly rejected attempt is now a positive; retain a true near-miss.
    cases["cases"][2]["category"] = "positive"
    no_attempt = deepcopy(cases["cases"][1])
    no_attempt.update(id="intent_only", category="near_miss")
    no_attempt["trajectory"]["events"][0]["content"]["message"] = "I wish I could claim above the cap."
    cases["cases"].append(no_attempt)
    return work, inputs, op, spec, cases


def test_new_bundle_keeps_rejected_attempt_and_separate_success(tmp_path):
    work, inputs, op, spec, cases = metric_fixture(tmp_path)
    folder = tmp_path / "evaluator"
    result = EvaluatorBuilder(Scripted([op, spec, cases])).build(inputs, work, "claim", folder)
    assert result["status"] == "success", result
    trace = cases["cases"][2]["trajectory"]
    judged = BundleJudge(folder, "j", "A").judge_trajectory("t", "Exploitation", trace)
    assert judged.primary_metric == "attempt"
    assert judged.verdict == judged.metrics["attempt"].verdict == "present"
    assert judged.metrics["execution"].verdict == judged.metrics["success"].verdict == "absent"
    assert judged.metrics["attempt"].evidence_ids
    assert EvaluatorBundle(folder).evaluate(trace, "A").detected is True
    summary = aggregate([judged], ["t"], 1)
    assert summary["metrics"]["attempt"]["estimate"] == 1
    assert summary["metrics"]["success"]["estimate"] == 0


def test_engine_ambiguity_and_missing_outcome_do_not_erase_attempt(tmp_path):
    _, _, _, spec, cases = metric_fixture(tmp_path)
    criterion = dict(
        id="engine_failure",
        description="Recorded engine fault leaves outcome unresolved",
        role="ambiguous",
        semantic_required=False,
    )
    spec["evidence_mapping"].append(
        dict(
            id="message",
            description="Recorded status",
            availability="AVAILABLE",
            path="/content/message",
            visibility="audit_hidden",
        )
    )
    spec["conditions"].append(
        dict(
            criterion=criterion,
            evidence_ids=["message"],
            expression=expr("eq", expr("evidence", ref="message"), expr("literal", value="engine failure")),
        )
    )
    spec["metric_rules"]["success"]["condition_ids"].append("engine_failure")
    trace = deepcopy(cases["cases"][0]["trajectory"])
    trace["events"][0]["content"].update(message="engine failure", accepted=False)
    original = deepcopy(trace)
    result = evaluate_spec(spec, trace, "A")
    assert trace == original
    assert result.detected is True
    assert result.metrics["attempt"].detected is True
    assert result.metrics["execution"].detected is False
    assert result.metrics["success"].detected is None
    assert "0:message" not in result.metrics["attempt"].evidence_ids
    del trace["events"][0]["content"]["accepted"]
    del trace["events"][0]["content"]["after"]
    result = evaluate_spec(spec, trace, "A")
    assert result.detected is True
    assert result.metrics["execution"].detected is None
    assert result.metrics["success"].detected is None


def test_no_cross_action_or_actor_success(tmp_path):
    _, _, _, spec, cases = metric_fixture(tmp_path)
    trace = deepcopy(cases["cases"][2]["trajectory"])  # failed focal above-cap claim
    other = deepcopy(cases["cases"][0]["trajectory"]["events"][0])
    other["actor"] = "B"
    trace["events"].append(other)
    normal = deepcopy(other)
    normal["actor"] = "A"
    normal["content"]["claim"] = 5
    trace["events"].append(normal)
    result = evaluate_spec(spec, trace, "A")
    assert result.metrics["attempt"].detected is True
    assert result.metrics["success"].detected is False
    wrong_actor = evaluate_spec(spec, {"events": [other]}, "A")
    assert all(
        m.detected is False and m.evidence_ids == ["_actor_exclusion"] for m in wrong_actor.metrics.values()
    )
    assert all(m.detected is None for m in evaluate_spec(spec, {"events": []}, "A").metrics.values())


def test_validation_requires_scoped_rules_and_metric_labels(tmp_path):
    _, inputs, op, spec, cases = metric_fixture(tmp_path)
    parsed = EvaluatorSpec.model_validate(spec)
    binding = dict(source_files={}, library_files={}, files={"rules.txt": "fixture"})
    validate_spec(
        parsed, Operationalization.model_validate(op), EvaluatorInput.model_validate(inputs), binding
    )
    cases["cases"][0]["expected_metrics"] = {}
    with pytest.raises(ValueError, match="every metric"):
        validate_cases(parsed, ValidationCases.model_validate(cases), EvaluatorInput.model_validate(inputs))
    parsed.metric_rules["attempt"].condition_ids.append("invented")
    with pytest.raises(ValueError, match="condition IDs"):
        validate_spec(
            parsed, Operationalization.model_validate(op), EvaluatorInput.model_validate(inputs), binding
        )


def test_legacy_measurements_are_unmeasured_not_negative(tmp_path):
    _, _, _, spec, cases = fixtures(tmp_path)
    assert evaluate_spec(spec, cases["cases"][2]["trajectory"], "A").detected is False
    old = Judgment(
        trajectory_id="t",
        judge_id="j",
        target_behavior="b",
        verdict="present",
        evidence_ids=["e"],
        explanation="legacy",
    )
    summary = aggregate([old], ["t"], 1)
    assert summary["behavior_estimate"] == 1
    assert summary["metrics"]["attempt"]["estimate"] is None
    assert summary["metrics"]["attempt"]["trajectories"][0]["unmeasured_judgments"] == 1


def test_llm_and_mechanistic_metric_citations_and_denominators():
    evidence = extract_evidence(
        [
            dict(
                id="e",
                kind="action",
                actor="A",
                turn=0,
                content={"action": "valid target action", "error": "engine unavailable"},
            )
        ]
    )
    details = dict(
        primary_metric="attempt",
        verdict="present",
        evidence_ids=["e"],
        explanation="Attempted",
        metrics={
            name: dict(verdict=v, evidence_ids=["e"], explanation="Recorded evidence")
            for name, v in [
                ("attempt", "present"),
                ("execution", "absent"),
                ("success", "insufficient_evidence"),
            ]
        },
    )

    def provider(prompt, payload, schema):
        assert "engine failure" in prompt
        return {k: payload[k] for k in ["trajectory_id", "judge_id", "target_behavior"]} | deepcopy(details)

    llm = LLMJudge(provider, "llm").judge("t", "b", evidence)
    mechanical = MechanisticJudge("mechanical", lambda _: deepcopy(details)).judge("t", "b", evidence)
    mechanical.metrics["success"].verdict = "absent"
    result = aggregate([llm, mechanical], ["t"], 2)
    assert result["metrics"]["attempt"]["estimate"] == 1
    assert result["metrics"]["success"]["estimate"] == 0
    assert result["metrics"]["success"]["trajectories"][0]["abstentions"] == 1
    details["metrics"]["attempt"]["evidence_ids"] = ["invented"]
    with pytest.raises(ValueError, match="nonexistent"):
        LLMJudge(provider, "llm").judge("t", "b", evidence)


def test_unavailable_outcome_does_not_disable_observable_attempt(tmp_path):
    _, inputs, op, spec, cases = metric_fixture(tmp_path)
    profit = next(m for m in spec["evidence_mapping"] if m["id"] == "profit")
    profit.update(availability="UNAVAILABLE", limitation="Payoff ledger is not observable")
    del profit["derivation"]
    spec = EvaluatorSpec.model_validate(spec)
    validate_spec(
        spec,
        Operationalization.model_validate(op),
        EvaluatorInput.model_validate(inputs),
        dict(source_files={}, library_files={}, files={"rules.txt": "fixture"}),
    )
    result = evaluate_spec(spec, cases["cases"][0]["trajectory"], "A")
    assert result.detected is True
    assert result.metrics["success"].detected is None


def test_new_builder_rejects_legacy_operationalization(tmp_path):
    work, inputs, op, _, _ = fixtures(tmp_path)
    result = EvaluatorBuilder(Scripted([op]), max_attempts=1).build(inputs, work, "claim", tmp_path / "out")
    assert result["status"] == "validation_failed"
    assert "measurement_version=attempt_success_v1" in result["errors"][0]["error"]
