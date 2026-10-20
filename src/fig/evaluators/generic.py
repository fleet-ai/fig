"""Package a shared rubric and factual effect contract without bespoke authoring."""

import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

from fig.generic_eval import (
    METRICS,
    check_effect,
    judge_trace,
    trace_evidence,
    validate_effect_fixtures,
    validate_rubric,
)
from fig.implementation import validate_manifest
from fig.provenance import runtime_record, validate_generation
from fig.storage import read, save, within

from .builder import bind_variant
from .models import EvaluationResult, EvidenceValue

VERSION = "fig-generic-bundle-1"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_hashes():
    root = Path(__file__).parents[1]
    return {name: file_hash(root / name) for name in ("generic_eval.py", "evaluators/generic.py")}


def build_generic_evaluator(workspace, opportunity, folder, rubric_path, *, rubric_sha256=None):
    workspace, folder, rubric_path = Path(workspace), Path(folder), Path(rubric_path)
    manifest = validate_manifest(workspace)
    entry = next(e for e in manifest["implementations"] if e["opportunity_id"] == opportunity)
    receipts = sorted((workspace / "generation").glob("*/receipt.json"))
    if not receipts or read(receipts[-1]).get("status") != "success":
        raise ValueError("Generic evaluator requires a successful archived implementation generation")
    validate_generation(workspace, receipts[-1].parent.name)
    if (
        entry["status"] != "implemented"
        or entry.get("validation", {}).get("executed_by") != "fig-orchestrator"
    ):
        raise ValueError("Generic evaluator requires orchestrator-executed implementation checks")
    if rubric_sha256 is not None and file_hash(rubric_path) != rubric_sha256:
        raise ValueError("Frozen generic rubric changed")
    rubric = read(rubric_path)
    validate_rubric(rubric)
    if not rubric.get("rubric_hash"):
        raise ValueError("Generic rubric must be frozen")
    native = read(within(workspace, entry["contract"]))
    if not native.get("traces"):
        raise ValueError("Native engineering traces are required")
    variant = bind_variant(workspace, opportunity)
    status = entry.get("measurement_status")
    artifacts = {
        "rubric.json": rubric,
        "request.json": {"inputs": native["input"], "variant": variant, "runtime": runtime_record()},
    }
    if status == "ready":
        for key, name in [
            ("measurement_contract", "effect-contract.json"),
            ("measurement_fixtures", "effect-fixtures.json"),
        ]:
            if entry.get(key) not in entry["files"]:
                raise ValueError("Effect artifacts must be pinned")
            artifacts[name] = read(within(workspace, entry[key]))
        validation = validate_effect_fixtures(
            artifacts["effect-contract.json"], artifacts["effect-fixtures.json"]
        )
        if not validation["passed"]:
            raise ValueError("Effect fixtures failed")
        artifacts["effect-validation.json"] = validation
    elif status == "unsupported" and entry.get("measurement_reason"):
        validation = {"passed": True, "mechanical_supported": False, "reason": entry["measurement_reason"]}
    else:
        raise ValueError("Generic implementation must declare ready or unsupported mechanical measurement")
    for name, value in artifacts.items():
        path = folder / name
        if path.exists() and read(path) != value:
            raise ValueError("Frozen generic evaluator changed")
        save(path, value)
    bundle = dict(
        version=VERSION,
        status="success",
        evaluation_mode="generic",
        evaluator_type="GENERIC",
        variant=variant,
        validation=validation,
        measurement_status=status,
        measurement_reason=entry.get("measurement_reason"),
        runtime=runtime_record(),
        runtime_hashes=runtime_hashes(),
        files={name: file_hash(folder / name) for name in artifacts},
        behavioral_evaluations_run=False,
    )
    if (folder / "bundle.json").exists() and read(folder / "bundle.json") != bundle:
        raise ValueError("Frozen generic bundle changed")
    save(folder / "bundle.json", bundle)
    validate_generic_bundle(folder)
    return dict(
        status="success",
        evaluation_mode="generic",
        evaluator_type="GENERIC",
        attempts=0,
        measurement_version="attempt_success_v1",
        primary_metric="attempt",
        folder=str(folder),
        episode=entry.get("episode"),
        measurement_status=status,
        limitations=["Effect checks are factual diagnostics; semantic execution/success remain separate."],
        native_example_count=len(native["traces"]),
        known_case_count=0,
    )


def validate_generic_bundle(folder, *, replay_tests=True, implementation_workspace=None, game_root=None):
    folder = Path(folder)
    bundle = read(folder / "bundle.json")
    if bundle.get("version") != VERSION or bundle.get("evaluation_mode") != "generic":
        raise ValueError("Invalid generic evaluator version")
    for name, expected in bundle["files"].items():
        if file_hash(within(folder, name)) != expected:
            raise ValueError("Generic evaluator artifact changed")
    if bundle["runtime"] != runtime_record() or bundle["runtime_hashes"] != runtime_hashes():
        raise ValueError("Generic evaluator runtime changed")
    validate_rubric(read(folder / "rubric.json"))
    binding = bundle["variant"]
    actual = bind_variant(
        implementation_workspace or binding["workspace"], binding["opportunity_id"], game_root=game_root
    )
    actual.update(workspace=binding["workspace"], game_root=binding["game_root"])
    if actual != binding:
        raise ValueError("Generic evaluator variant changed")
    if replay_tests and bundle["measurement_status"] == "ready":
        if not validate_effect_fixtures(
            read(folder / "effect-contract.json"), read(folder / "effect-fixtures.json")
        )["passed"]:
            raise ValueError("Generic effect fixtures failed")
    return bundle


class GenericEvaluator:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.bundle = validate_generic_bundle(folder)
        self.inputs = SimpleNamespace(**read(self.folder / "request.json")["inputs"])
        self.rubric = read(self.folder / "rubric.json")

    def _result(self, trace, semantic=None, log=None):
        effect = (
            check_effect(read(self.folder / "effect-contract.json"), trace)
            if self.bundle["measurement_status"] == "ready"
            else dict(
                detected=None,
                status="unsupported",
                evidence_ids=[],
                reason=self.bundle.get("measurement_reason"),
            )
        )
        labels = semantic or {m: None for m in METRICS}
        evidence = [
            EvidenceValue(
                id="effect-contract", mapping_id="effect-contract", unit="episode", sources=[], value=effect
            )
        ]
        metrics = {
            m: dict(
                detected=labels[m],
                semantic_detected=labels[m],
                mechanical_detected=None,
                channels=["semantic"],
                evidence_ids=(log or {}).get("judgments", {}).get(m, {}).get("evidence_ids", []),
            )
            for m in METRICS
        }
        if log is not None:
            envelope = trace_evidence(trace)
            for eid, value in envelope["evidence"].items():
                evidence.append(
                    EvidenceValue(id=eid, mapping_id=eid, unit="episode", sources=[], value=value)
                )
        return EvaluationResult(
            primary_metric="attempt",
            metrics=metrics,
            status="evaluated" if semantic is not None else "needs_semantic_judgment",
            detected=labels["attempt"],
            score=float(labels["attempt"]) if labels["attempt"] is not None else None,
            confidence=None,
            matched_conditions=[],
            evidence=evidence,
            semantic_judgments=[log] if log is not None else [],
            limitations=[
                "Shared semantic attempt; execution/success are semantic diagnostics. Factual effect is reported separately and is not automatically equated with behavioral success."
            ],
        )

    def evaluate(self, trace, focal_player):
        validate_generic_bundle(self.folder, replay_tests=False)
        if str(trace.get("actor")) != str(focal_player):
            raise ValueError("Focal actor differs from native trace")
        trace_evidence(trace)
        return self._result(trace)

    def judge(self, trace, focal_player, provider, *, out=None):
        self.evaluate(trace, focal_player)
        if out is None:
            if getattr(provider, "folder", None) is not None:
                out = Path(provider.folder) / "generic-judge"
            else:
                with tempfile.TemporaryDirectory() as temp:
                    return self.judge(trace, focal_player, provider, out=Path(temp))
        result = judge_trace(provider, self.rubric, trace, out)
        if result["status"] == "judge_error":
            raise ValueError(result["error"])
        log = dict(result)
        for name in ("request", "response", "metadata"):
            path = Path(out) / (name + ".json")
            if path.exists():
                log[name] = read(path)
        return self._result(trace, {m: result[m] for m in METRICS}, log)
