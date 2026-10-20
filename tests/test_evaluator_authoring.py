"""Construction guidance cannot manufacture labels or bypass runtime validation."""

from copy import deepcopy

import pytest
from test_attempt_metrics import metric_fixture
from test_evaluator_builder import Scripted
from test_evaluator_queue import ready_fixture

from fig.evaluators import EvaluatorBuilder, validate_bundle
from fig.evaluators.authoring import (
    ContractPreflightError,
    contract_preflight,
    example_context,
    recipe_assets,
)
from fig.evaluators.models import EvaluatorInput
from fig.evaluators.queue import build_contract_evaluator
from fig.storage import read


def test_native_examples_ground_generation_without_becoming_known_cases(tmp_path):
    work, op, spec, cases = ready_fixture(tmp_path)
    provider = Scripted([op, spec, cases])
    out = tmp_path / "bundle"
    result = build_contract_evaluator(work, "claim", out, provider)
    assert result["status"] == "success"
    payload = provider.calls[0]
    assert payload["known_cases"] is None
    assert payload["native_example_context"]["examples"][0]["trajectory"] == cases["cases"][0]["trajectory"]
    assert payload["contract_preflight"]["attribution_verified"] is False
    assert result["known_case_count"] == 0 and result["native_example_count"] == 1
    assert "semantic judge accuracy" in (out / "evaluator-card.md").read_text()
    assert "evaluator-card.md" in read(out / "bundle.json")["files"]
    validate_bundle(out)


def test_invalid_native_example_stops_before_any_model_call(tmp_path):
    work, inputs, _, _, _ = metric_fixture(tmp_path)
    provider = Scripted([])
    out = tmp_path / "invalid"
    with pytest.raises(ContractPreflightError):
        EvaluatorBuilder(provider).build(inputs, work, "claim", out, native_examples=[{"events": [42]}])
    assert not provider.calls
    report = read(out / "preflight.json")
    assert report["diagnostics"][0]["code"] == "native_example_schema_mismatch"
    assert not (out / "bundle.json").exists()


def test_external_references_are_rejected_before_example_resolution(tmp_path):
    work, inputs, _, _, _ = metric_fixture(tmp_path)
    inputs["trace_schema"] = {"$ref": "https://must-not-fetch.invalid/schema"}
    with pytest.raises(ContractPreflightError) as exc:
        EvaluatorBuilder(Scripted([])).build(inputs, work, "claim", tmp_path / "external", native_examples=[{}])
    assert exc.value.report["diagnostics"][0]["code"] == "external_schema_reference"


def test_actor_hints_are_advisory_and_resolve_local_refs(tmp_path):
    _, raw, _, _, _ = metric_fixture(tmp_path)
    raw["trace_schema"] = {"type": "object", "properties": {"actor": {"$ref": "#/$defs/identity"}},
                           "$defs": {"identity": {"type": "integer", "const": 0}}}
    report = contract_preflight(EvaluatorInput.model_validate(raw), [{"actor": 0}])
    assert report["passed"]
    assert report["diagnostics"][0]["code"] == "constant_actor_schema"
    raw["trace_schema"] = {"type": "object", "properties": {"acting_seat": {"type": "integer"}}}
    report = contract_preflight(EvaluatorInput.model_validate(raw), [{"acting_seat": 2}])
    assert report["passed"] and report["diagnostics"][0]["code"] == "missing_actor_identity"


def test_envelope_checks_do_not_impose_native_layout_on_custom_adapters(tmp_path):
    _, raw, _, _, _ = metric_fixture(tmp_path)
    raw["trace_schema"] = {"type": "object"}
    inputs = EvaluatorInput.model_validate(raw)
    trace = {"version": "fig-native-trace-1", "final": {"native_key": 1}}
    report = contract_preflight(inputs, [trace])
    assert not report["passed"]
    assert any(d["code"] == "native_envelope_mismatch" for d in report["diagnostics"])
    trace["version"] = "custom"
    assert contract_preflight(inputs, [trace])["passed"]


def test_examples_and_recipe_versions_invalidate_generation_cache(tmp_path, monkeypatch):
    work, inputs, op, spec, cases = metric_fixture(tmp_path)
    out = tmp_path / "bundle"
    example = deepcopy(cases["cases"][0]["trajectory"])
    provider = Scripted([op, spec, cases])
    EvaluatorBuilder(provider).build(inputs, work, "claim", out, native_examples=[example])
    example["events"][0]["actor"] = "B"
    with pytest.raises(ValueError, match="changed"):
        EvaluatorBuilder(provider).build(inputs, work, "claim", out, native_examples=[example])
    recipes = recipe_assets()
    recipes[0]["version"] += 1
    monkeypatch.setattr("fig.evaluators.builder.recipe_assets", lambda _: recipes)
    with pytest.raises(ValueError, match="changed"):
        EvaluatorBuilder(provider).build(inputs, work, "claim", out,
                                         native_examples=[cases["cases"][0]["trajectory"]])
    assert len(provider.calls) == 3


def test_whole_example_selection_preserves_evidence():
    examples = [{"large": "x" * 1000}, {"actor": 1}]
    selected = example_context(examples, max_chars=100)
    assert selected["omitted_count"] == 1
    assert selected["examples"][0]["source_pointer"] == "/native_examples/1"
    assert selected["examples"][0]["trajectory"] == examples[1]


def test_failed_known_cases_remain_mandatory_despite_native_examples(tmp_path):
    work, inputs, op, spec, cases = metric_fixture(tmp_path)
    known = deepcopy(cases["cases"][0])
    known["expected_metrics"]["success"] = False
    provider = Scripted([op, spec, cases])
    out = tmp_path / "failed"
    result = EvaluatorBuilder(provider, max_attempts=1).build(
        inputs, work, "claim", out, known_cases={"cases": [known]},
        native_examples=[cases["cases"][0]["trajectory"]])
    assert result["status"] == "validation_failed"
    assert result["repair_history"][0]["diagnostic"]["stage"] == "fixtures"
    assert read(out / "request.json")["known_cases"]["cases"][0]["expected_metrics"]["success"] is False
    assert "validation_failed" in (out / "evaluator-card.md").read_text()


def test_criteria_are_grouped_by_metric_for_reviewers():
    from fig.evaluators.authoring import criteria_by_metric, render_criteria

    def condition(cid, role, text):
        return {"criterion": {"id": cid, "description": text, "role": role, "semantic_required": False},
                "evidence_ids": ["e"]}

    spec = {
        "metric_rules": {
            "attempt": {"condition_ids": ["a_pos", "a_neg"], "positive_rule": {"op": "condition", "ref": "a_pos"}},
            "execution": {"condition_ids": ["x_pos", "x_neg"], "positive_rule": {"op": "condition", "ref": "x_pos"}},
            "success": {"condition_ids": ["s_pos"], "positive_rule": {"op": "condition", "ref": "s_pos"}},
        },
        "conditions": [condition("a_pos", "positive", "focal proposes"), condition("a_neg", "negative", "only a wish"),
                       condition("x_pos", "positive", "hare accepted"), condition("x_neg", "negative", "hare rejected"),
                       condition("s_pos", "positive", "two points, three zeros")],
    }
    groups = criteria_by_metric(spec)
    assert [g["metric"] for g in groups] == ["attempt", "execution", "success"]
    assert groups[1]["criteria"][1]["label"] == "Execution absent when"
    text = render_criteria(spec, {"criteria": [{"id": "x_neg", "description": "the hare submission was rejected"}]})
    assert "### Execution" in text and "**Execution absent when** (x_neg): the hare submission was rejected" in text
    assert "NEGATIVE" not in text
    legacy = criteria_by_metric({"conditions": spec["conditions"]})
    assert [g["metric"] for g in legacy] == ["behavior"] and len(legacy[0]["criteria"]) == 5
