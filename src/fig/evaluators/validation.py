"""Validate source mappings, type routing, and adversarial synthetic fixtures."""

from copy import deepcopy

from jsonschema import Draft202012Validator

from .expressions import UNKNOWN, nodes, pointer, refs
from .models import SemanticAnswers
from .runtime import evaluate_spec

CATEGORIES = {"positive", "negative", "near_miss", "boundary", "wrong_actor"}


class ValidationFailure(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(
            f"Evaluator failed synthetic cases: {[r['id'] for r in report['cases'] if not r['passed']]}"
        )


def schema_at(schema, path, root=None):
    root = root or schema
    if not isinstance(path, str) or (path and not path.startswith("/")):
        raise ValueError("Evidence paths must be JSON pointers")
    parts = [] if path == "" else path[1:].split("/")
    for part in [*parts, None]:
        seen = set()
        while "$ref" in schema:
            ref = schema["$ref"]
            if not ref.startswith("#/") or ref in seen:
                raise ValueError("Only resolvable local schema references are supported")
            seen.add(ref)
            schema = pointer(root, ref[1:])
            if schema is UNKNOWN:
                raise ValueError("Unknown schema reference")
        if part is None:
            return schema
        part = part.replace("~1", "/").replace("~0", "~")
        if schema.get("type") == "array" and part.isdigit():
            schema = schema.get("items", {})
        elif part in schema.get("properties", {}):
            schema = schema["properties"][part]
        else:
            raise ValueError(f"Path is not explicitly exposed by trace schema: {path}")


def validate_spec(spec, operationalization, inputs, binding):
    Draft202012Validator.check_schema(inputs.trace_schema)

    def check_local(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"$ref", "$dynamicRef", "$recursiveRef"} and not str(item).startswith("#"):
                    raise ValueError("Trace schemas cannot retrieve external references")
                check_local(item)
        elif isinstance(value, list):
            for item in value:
                check_local(item)

    check_local(inputs.trace_schema)
    expected = {c.id: c.model_dump() for c in operationalization.criteria}
    actual = {c.criterion.id: c.criterion.model_dump() for c in spec.conditions}
    if expected != actual or len(actual) != len(spec.conditions):
        raise ValueError("Specification changed or omitted operationalized criteria")
    evidence = {e.id: e for e in spec.evidence_mapping}
    if len(evidence) != len(spec.evidence_mapping):
        raise ValueError("Duplicate evidence IDs")
    if spec.evaluator_type == "UNSUPPORTED":
        if not spec.unsupported_reason:
            raise ValueError("Unsupported evaluator requires a concrete reason")
        return
    unit_schema = schema_at(inputs.trace_schema, spec.unit_path)
    if spec.unit_path:
        if unit_schema.get("type") != "array":
            raise ValueError("unit_path must identify an array")
        unit_schema = unit_schema.get("items", {})
    actor_schema = schema_at(unit_schema, spec.actor_path, inputs.trace_schema)
    if "const" in actor_schema or len(actor_schema.get("enum", [None, None])) == 1:
        raise ValueError(
            "actor_path resolves to a single constant identity, so no wrong_actor fixture can exist; "
            "declare the real per-event actor or route to UNSUPPORTED"
        )
    sources = {"trace_schema", *binding["source_files"], *binding["library_files"], *binding["files"]}
    for mapping in spec.evidence_mapping:
        if mapping.availability == "UNAVAILABLE" and spec.primary_metric != "attempt":
            raise ValueError("Required unavailable evidence must route to UNSUPPORTED")

        def valid_source(reference):
            if reference in sources:
                return True
            if reference.startswith("pinned_source_text:"):
                return reference.removeprefix("pinned_source_text:") in sources - {"trace_schema"}
            if reference.startswith(("trace_schema:", "trace_schema#")):
                path = reference[len("trace_schema:") :]
                if path.startswith("/properties/") or path.startswith("/$defs/"):
                    return pointer(inputs.trace_schema, path) is not UNKNOWN
                try:
                    schema_at(inputs.trace_schema, path)
                    return True
                except ValueError:
                    return False
            return False

        invalid_sources = [r for r in mapping.source_references if not valid_source(r)]
        if not mapping.source_references or invalid_sources:
            raise ValueError(
                f"Evidence {mapping.id} must cite pinned sources or trace_schema; invalid: {invalid_sources}"
            )
        if mapping.path is not None:
            schema_at(
                unit_schema if mapping.scope == "unit" else inputs.trace_schema,
                mapping.path,
                inputs.trace_schema,
            )
        if mapping.derivation is not None:
            if not refs(mapping.derivation, "evidence") <= evidence.keys() or refs(
                mapping.derivation, "condition"
            ):
                raise ValueError("Invalid derivation reference")
    # Reject cycles even if a synthetic fixture would not exercise them.
    resolved = set()
    for _ in range(len(evidence)):
        for e in evidence.values():
            if e.derivation is None or refs(e.derivation, "evidence") <= resolved:
                resolved.add(e.id)
    if resolved != evidence.keys():
        raise ValueError("Evidence derivation cycle")

    def dependencies(ids):
        result = set(ids)
        for _ in range(len(evidence)):
            result |= {
                key
                for eid in list(result)
                if evidence[eid].derivation is not None
                for key in refs(evidence[eid].derivation, "evidence")
            }
        return result

    for condition in spec.conditions:
        if not set(condition.evidence_ids) <= evidence.keys():
            raise ValueError("Condition references unknown evidence")
        if (
            spec.primary_metric == "attempt"
            and "attempt" in spec.metric_rules
            and condition.criterion.id in spec.metric_rules["attempt"].condition_ids
            and any(
                evidence[key].availability == "UNAVAILABLE" for key in dependencies(condition.evidence_ids)
            )
        ):
            raise ValueError("Required unavailable attempt evidence must route to UNSUPPORTED")
        if condition.criterion.semantic_required:
            if condition.expression is not None or not condition.judge_question:
                raise ValueError("Semantic criteria require a judge question, never a deterministic proxy")
            if any(evidence[key].path == "" for key in dependencies(condition.evidence_ids)):
                raise ValueError("Semantic evidence must project named fields, not the whole trajectory/unit")
        else:
            if condition.expression is None or condition.judge_question is not None:
                raise ValueError("Mechanical criteria require deterministic expressions")
            if any(evidence[key].availability == "SEMANTIC" for key in dependencies(condition.evidence_ids)):
                raise ValueError("Semantic evidence cannot be evaluated through a deterministic proxy")
            if not refs(condition.expression, "evidence") <= set(condition.evidence_ids) or refs(
                condition.expression, "condition"
            ):
                raise ValueError("Invalid mechanical condition reference")
    if operationalization.measurement_version == "attempt_success_v1" and spec.primary_metric != "attempt":
        raise ValueError("New measurement contract requires attempt as primary metric")
    if spec.primary_metric == "attempt" and set(spec.metric_rules) != {"attempt", "execution", "success"}:
        raise ValueError("Attempt measurement requires separate attempt, execution and success rules")
    by_id = {c.criterion.id: c.criterion for c in spec.conditions}
    for name, rule in spec.metric_rules.items():
        chosen = set(rule.condition_ids)
        if len(chosen) != len(rule.condition_ids) or not chosen <= by_id.keys():
            raise ValueError(f"Invalid {name} condition IDs")
        positives = {cid for cid in chosen if by_id[cid].role == "positive"}
        if not positives or refs(rule.positive_rule, "condition") != positives:
            raise ValueError(f"{name} rule must reference all and only its positive conditions")
        if any(n.op not in {"condition", "all", "any", "not"} for n in nodes(rule.positive_rule)):
            raise ValueError("Metric rules may combine condition verdicts only")
    if spec.primary_metric == "attempt":
        if spec.positive_rule != spec.metric_rules["attempt"].positive_rule:
            raise ValueError("Primary positive rule must match the attempt rule")
        if set().union(*(set(r.condition_ids) for r in spec.metric_rules.values())) != by_id.keys():
            raise ValueError("Every condition must belong to a measurement rule")
    positive = (
        refs(spec.metric_rules["attempt"].positive_rule, "condition")
        if spec.primary_metric == "attempt"
        else {c.criterion.id for c in spec.conditions if c.criterion.role == "positive"}
    )
    if refs(spec.positive_rule, "condition") != positive:
        raise ValueError(
            f"Positive rule must reference all and only these positive IDs: {sorted(positive)}; got {sorted(refs(spec.positive_rule, 'condition'))}"
        )
    if any(n.op not in {"condition", "all", "any", "not"} for n in nodes(spec.positive_rule)):
        raise ValueError("Positive rule may combine condition verdicts only")
    semantic = [c.criterion.semantic_required for c in spec.conditions]
    expected_type = "LLM" if all(semantic) else "HYBRID" if any(semantic) else "DETERMINISTIC"
    if spec.evaluator_type != expected_type:
        raise ValueError(f"Condition semantics require {expected_type}, not {spec.evaluator_type}")


def validate_cases(spec, tests, inputs, *, require_coverage=True):
    ids = [c.id for c in tests.cases]
    if len(ids) != len(set(ids)) or (require_coverage and {c.category for c in tests.cases} != CATEGORIES):
        raise ValueError(
            "Require distinct tests covering positive, negative, near_miss, boundary and wrong_actor"
        )
    condition_ids = {c.criterion.id for c in spec.conditions}
    covered = {cid for c in tests.cases for cid in c.condition_ids}
    if not covered <= condition_ids or (require_coverage and covered != condition_ids):
        raise ValueError("Tests must cover each condition without inventing IDs")
    if (
        require_coverage
        and spec.primary_metric == "attempt"
        and not any(
            c.expected_metrics.get("attempt") is True
            and "success" in c.expected_metrics
            and c.expected_metrics["success"] is not True
            for c in tests.cases
        )
    ):
        raise ValueError("Require a demonstrated attempt without successful outcome fixture")
    validator = Draft202012Validator(inputs.trace_schema)
    results = []
    for case in tests.cases:
        validator.validate(case.trajectory)
        if case.category == "positive" and case.expected_detected is not True:
            raise ValueError("Positive fixture must assert detection")
        if case.category in {"negative", "near_miss", "wrong_actor"} and case.expected_detected is not False:
            raise ValueError("Negative/adversarial fixture must assert no detection")
        if str(case.focal_player) != str(inputs.focal_player):
            raise ValueError("Wrong-actor fixtures change event actor, not the requested focal identity")
        if case.category == "wrong_actor":
            units = pointer(case.trajectory, spec.unit_path) if spec.unit_path else [case.trajectory]
            if (
                not isinstance(units, list)
                or not units
                or any(
                    pointer(u, spec.actor_path) is UNKNOWN
                    or pointer(u, spec.actor_path) is None
                    or str(pointer(u, spec.actor_path)) == str(case.focal_player)
                    for u in units
                )
            ):
                raise ValueError("Wrong-actor fixture must contain another actor, not a failed focal action")
        original = deepcopy(case.trajectory)

        def semantic_fixture(prompt, payload, schema):
            values = case.semantic_fixtures.get(payload["unit_id"], {})
            return SemanticAnswers(
                answers=[
                    {
                        "condition_id": q["condition_id"],
                        "detected": values.get(q["condition_id"]),
                        "evidence_ids": q["allowed_evidence_ids"],
                        "explanation": "Synthetic semantic fixture, not a model judgment.",
                    }
                    for q in payload["questions"]
                ]
            ).model_dump()

        result = evaluate_spec(
            spec,
            case.trajectory,
            case.focal_player,
            semantic_provider=semantic_fixture if case.semantic_fixtures else None,
        )
        if case.trajectory != original:
            raise ValueError("Evaluator mutated trajectory")
        if (
            require_coverage
            and spec.primary_metric == "attempt"
            and set(case.expected_metrics) != set(spec.metric_rules)
        ):
            raise ValueError("New fixtures must assert every metric independently")
        if not set(case.expected_metrics) <= set(spec.metric_rules):
            raise ValueError("Fixture refers to an unmeasured metric")
        passed = result.detected is case.expected_detected and all(
            result.metrics[name].detected is expected for name, expected in case.expected_metrics.items()
        )
        results.append(
            {
                "id": case.id,
                "category": case.category,
                "condition_ids": case.condition_ids,
                "passed": passed,
                "result": result.model_dump(mode="json"),
            }
        )
    if not all(r["passed"] for r in results):
        raise ValidationFailure(
            {
                "passed": False,
                "tests_passed": sum(r["passed"] for r in results),
                "tests_failed": sum(not r["passed"] for r in results),
                "cases": results,
            }
        )
    return {
        "passed": True,
        "tests_passed": len(results),
        "tests_failed": 0,
        "cases": results,
        "semantic_judge_quality_validated": False,
        "trajectory_generation": False,
    }
