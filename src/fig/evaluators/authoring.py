"""Versioned authoring recipes, conservative contract checks and artifact reports.

These guide construction only. Runtime semantics and validation remain authoritative.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from typing import Literal

from jsonschema import Draft202012Validator

from fig.storage import digest

from .expressions import UNKNOWN, pointer


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Literal["error", "warning"]
    stage: Literal["implementation", "specification", "fixtures"]
    path: str
    message: str
    repair: str


class ContractPreflightError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("Native contract preflight failed: " + ", ".join(
            d["code"] for d in report["diagnostics"] if d["severity"] == "error"
        ))


def recipe_assets(measurement_version="attempt_success_v1", *, implementation=False):
    names = ["trace-contract.md"]
    if implementation:
        names.append("recorder-template.py.txt")
    elif measurement_version == "attempt_success_v1":
        names.append("attempt-metrics.md")
    root = files("fig.evaluators").joinpath("recipes")
    return [
        {"id": name, "version": 1, "sha256": hashlib.sha256(content.encode()).hexdigest(),
         "content": content}
        for name in names
        for content in [root.joinpath(name).read_text()]
    ]


def _external_refs(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"$ref", "$dynamicRef", "$recursiveRef"} and not str(item).startswith("#"):
                yield str(item)
            yield from _external_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _external_refs(item)


def _actor_candidates(schema):
    """Only hints: do not infer arbitrary field meanings or reject custom adapters."""
    names = {"actor", "player", "player_id", "focal_player", "speaker", "before_player"}

    def walk(node, path="", seen=()):
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            ref = node["$ref"]
            if ref in seen or not ref.startswith("#/"):
                return
            target = pointer(schema, ref[1:])
            if target is not UNKNOWN:
                yield from walk(target, path, (*seen, ref))
            return
        for name, child in node.get("properties", {}).items():
            child_path = path + "/" + name.replace("~", "~0").replace("/", "~1")
            if name in names and isinstance(child, dict):
                resolved = child
                if "$ref" in child and child["$ref"].startswith("#/"):
                    resolved = pointer(schema, child["$ref"][1:])
                if isinstance(resolved, dict):
                    yield {"path": child_path, "constant": "const" in resolved or
                           len(resolved.get("enum", [0, 1])) == 1}
            yield from walk(child, child_path, seen)
        if "items" in node:
            yield from walk(node["items"], path + "/0", seen)

    return list(walk(schema))


def contract_preflight(inputs, native_examples):
    diagnostics = []

    def add(code, severity, path, message, repair):
        diagnostics.append(asdict(Diagnostic(code, severity, "implementation", path, message, repair)))

    schema = inputs.trace_schema
    refs = list(_external_refs(schema))
    if refs:
        add("external_schema_reference", "error", "/trace_schema", str(refs),
            "Use self-contained local schema references; preflight never fetches schemas.")
    try:
        Draft202012Validator.check_schema(schema)
    except Exception as error:
        add("invalid_trace_schema", "error", "/trace_schema", str(error), "Repair the native contract schema.")
    candidates = _actor_candidates(schema) if not diagnostics else []
    if not diagnostics and not candidates:
        add("missing_actor_identity", "warning", "/trace_schema",
            "No conventional actor identity field was found; custom identity fields need source verification.",
            "Expose the actual actor in the contract; never infer identity from coalition membership.")
    elif candidates and all(c["constant"] for c in candidates):
        add("constant_actor_schema", "warning", "/trace_schema",
            "All named identity candidates are constant; wrong-actor validation may be impossible.",
            "Repair the upstream actor contract or explain unsupported attribution; do not widen it in fixtures.")
    if not any(d["severity"] == "error" for d in diagnostics):
        validator = Draft202012Validator(schema)
        for index, example in enumerate(native_examples):
            try:
                errors = list(validator.iter_errors(example))
            except Exception as error:
                add("unresolvable_trace_schema", "error", "/trace_schema", str(error),
                    "Repair local schema references before evaluator generation.")
                break
            for error in errors[:10]:
                location = "/".join(str(x).replace("~", "~0").replace("/", "~1")
                                    for x in error.absolute_path)
                add("native_example_schema_mismatch", "error", f"/native_examples/{index}/{location}",
                    error.message, "Repair the recorded contract/adapter; do not relabel native examples.")
            if not errors and isinstance(example, dict) and example.get("version") == "fig-native-trace-1":
                snapshots = [(f"/{name}", example[name]) for name in ("initial", "final") if name in example]
                for collection in ("decisions", "other_actions"):
                    for receipt_index, receipt in enumerate(example.get(collection, [])):
                        if isinstance(receipt, dict):
                            snapshots.extend((f"/{collection}/{receipt_index}/{name}", receipt[name])
                                             for name in ("before", "after") if name in receipt)
                for path, snapshot in snapshots:
                    if not (isinstance(snapshot, dict) and isinstance(snapshot.get("fields"), dict)
                            and isinstance(snapshot.get("unencoded"), list)):
                        add("native_envelope_mismatch", "error", f"/native_examples/{index}{path}",
                            "fig-native-trace-1 snapshots require fields/unencoded envelopes.",
                            "Repair the native recorder/contract; do not flatten audit snapshots.")
    return {"version": "fig-contract-preflight-1", "passed": not any(
        d["severity"] == "error" for d in diagnostics), "diagnostics": diagnostics,
        "actor_candidates": candidates, "native_example_count": len(native_examples),
        "attribution_verified": False}


def example_context(examples, *, max_chars=64000, max_examples=3):
    """Select whole examples only; no truncated or synthesized trajectory fields."""
    selected, used = [], 0
    for index, example in enumerate(examples):
        size = len(json.dumps(example, ensure_ascii=False))
        if len(selected) < max_examples and used + size <= max_chars:
            selected.append({"source_pointer": f"/native_examples/{index}",
                             "sha256": digest(example), "trajectory": example})
            used += size
    return {"role": "unlabeled engineering examples; not known_cases or behavioral observations",
            "examples": selected, "omitted_count": len(examples) - len(selected),
            "selection": {"max_chars": max_chars, "max_examples": max_examples}}


def repair_diagnostic(error):
    message = str(error)
    if hasattr(error, "report") or any(text in message for text in (
        "fixture", "Tests must cover", "Require distinct tests", "Positive fixture", "Wrong-actor"
    )):
        code, stage, repair = "fixture_metric_mismatch", "fixtures", (
            "Inspect the saved case verdicts and condition evidence. Correct demonstrably inconsistent "
            "generated cases or mappings; preserve frozen criteria and user known_cases.")
    elif "constant identity" in message:
        code, stage, repair = "constant_actor_schema", "implementation", "Repair the contract or report unsupported."
    elif "unavailable" in message and "UNSUPPORTED" in message:
        code, stage, repair = "required_evidence_unavailable", "specification", (
            "Report unsupported only when primary evidence is unavailable; downstream-only gaps remain unknown.")
    elif "Path is not explicitly" in message or "cite pinned sources" in message:
        code, stage, repair = "evidence_mapping_invalid", "specification", (
            "Inspect native examples and declared schema; use exact pinned source keys and declared pointers.")
    else:
        code, stage, repair = "specification_validation_failed", "specification", (
            "Repair the exact saved validator error without changing the operationalization.")
    return asdict(Diagnostic(code, "error", stage, "", message, repair))


def write_reports(folder, summary, spec, preflight):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["# Evaluator card", "", f"Status: **{summary['status']}**.", "",
             f"Game: {summary['variant']['game']}; opportunity: {summary['variant']['opportunity_id']}.",
             f"Final variant entry hash: `{summary['variant']['entry_hash']}`.", "",
             "Sources: [request](request.json), [preflight](preflight.json), "
             "[recipe assets](authoring-recipes.json).", "",
             "Native examples are unlabeled engineering records. Synthetic fixtures validate plumbing; "
             "semantic judge accuracy and behavioral efficacy are **unmeasured**.", ""]
    if spec is not None:
        lines += [f"Evaluator type: {spec.evaluator_type}; primary metric: {spec.primary_metric}.", "",
                  "## Criteria, evidence and checks", "",
                  "| Criterion | Metrics | Method | Evidence | Fixture IDs |",
                  "| --- | --- | --- | --- | --- |"]
        cases = summary.get("validation", {}).get("cases", [])
        # Condition coverage is in the frozen case definitions, not inferred from pass counts.
        from fig.storage import read
        frozen_cases = read(folder / "cases.json")["cases"] if (folder / "cases.json").exists() else []
        for condition in spec.conditions:
            cid = condition.criterion.id
            metrics = [name for name, rule in spec.metric_rules.items() if cid in rule.condition_ids]
            coverage = [c["id"] for c in frozen_cases if cid in c.get("condition_ids", [])]
            lines.append("| " + " | ".join(map(cell, [cid + ": " + condition.criterion.description,
                         ", ".join(metrics) or "legacy", "semantic" if condition.criterion.semantic_required
                         else "mechanical", ", ".join(condition.evidence_ids), ", ".join(coverage)])) + " |")
        lines += ["", "## Evidence mappings", "", "| ID | Availability | Scope / pointer | Limitation |",
                  "| --- | --- | --- | --- |"]
        for evidence in spec.evidence_mapping:
            lines.append("| " + " | ".join(map(cell, [evidence.id, evidence.availability,
                         f"{evidence.scope}: {evidence.path}", evidence.limitation or ""])) + " |")
        lines += ["", "## Limitations", "", *["- " + cell(x) for x in summary.get("limitations", [])], "",
                  f"Frozen synthetic case results recorded: {len(cases)}. "
                  "See [validation](validation.json) when generated."]
    lines += ["", "## Contract diagnostics", "", *[
        f"- `{d['code']}` at `{d['path']}`: {cell(d['message'])}" for d in preflight["diagnostics"]]]
    (folder / "evaluator-card.md").write_text("\n".join(lines) + "\n")
    repairs = ["# Evaluator repair report", "", "Operationalized criteria stay frozen across repairs.", ""]
    for failure in summary.get("repair_history", []):
        number = failure["attempt"]
        d = failure.get("diagnostic", {})
        repairs += [f"## Attempt {number}", "", f"[{d.get('code', 'validation_error')}]"
                    f"(attempts/{number}/failure.json): {cell(failure['error'])}", "",
                    "Suggested repair: " + d.get("repair", "See saved validator output."), ""]
    repairs += [f"Final status: {summary['status']}. Suggestions are not claims that a fix succeeded."]
    (folder / "repair-report.md").write_text("\n".join(repairs) + "\n")


METRIC_ORDER = ("attempt", "execution", "success")
ROLE_LABEL = {"positive": "present when", "negative": "absent when", "ambiguous": "unresolved when"}


def criteria_by_metric(spec, operationalization=None):
    """Group a spec's conditions under attempt / execution / success with reviewer-facing labels.

    Human reviewers read a flat POSITIVE/NEGATIVE list as verdicts on the focal player. This
    view names the metric each criterion gates and phrases negatives as the act or effect not
    occurring. Legacy specs without metric_rules fall back to one "behavior" group.
    """
    spec = spec if isinstance(spec, dict) else spec.model_dump(mode="json")
    descriptions = {}
    if operationalization is not None:
        operationalization = (operationalization if isinstance(operationalization, dict)
                              else operationalization.model_dump(mode="json"))
        descriptions = {c["id"]: c["description"] for c in operationalization.get("criteria", [])}
    conditions = {c["criterion"]["id"]: c["criterion"] for c in spec.get("conditions", [])}
    rules = spec.get("metric_rules") or {}
    groups = []
    metrics = [m for m in METRIC_ORDER if m in rules] or ["behavior"]
    for metric in metrics:
        ids = rules[metric]["condition_ids"] if metric in rules else list(conditions)
        rows = []
        for cid in ids:
            criterion = conditions.get(cid)
            if criterion is None:
                continue
            rows.append({
                "id": cid,
                "role": criterion["role"],
                "label": f"{metric.capitalize()} {ROLE_LABEL[criterion['role']]}",
                "description": descriptions.get(cid, criterion["description"]),
                "semantic_required": criterion.get("semantic_required", False),
            })
        groups.append({"metric": metric, "criteria": rows})
    return groups


def render_criteria(spec, operationalization=None):
    """Markdown for review packets: one section per metric, no bare NEGATIVE tags."""
    lines = []
    for group in criteria_by_metric(spec, operationalization):
        lines.append(f"### {group['metric'].capitalize()}")
        for row in group["criteria"]:
            lines.append(f"- **{row['label']}** ({row['id']}): {row['description']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
