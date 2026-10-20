"""Offline bundle validation and opt-in evidence-only semantic judging."""

import hashlib
from pathlib import Path

from jsonschema import Draft202012Validator

from fig.provenance import runtime_record
from fig.storage import digest, read, within

from .builder import bind_variant
from .models import EvaluatorInput, EvaluatorSpec, KnownCases, Operationalization, ValidationCases
from .runtime import evaluate_spec
from .validation import validate_cases, validate_spec


def validate_bundle(folder, *, replay_tests=True, implementation_workspace=None, game_root=None):
    folder = Path(folder).resolve()
    bundle = read(folder / "bundle.json")
    if bundle.get("evaluation_mode") == "generic":
        from .generic import validate_generic_bundle
        return validate_generic_bundle(folder, replay_tests=replay_tests,
            implementation_workspace=implementation_workspace, game_root=game_root)
    for name, sha in bundle["files"].items():
        if hashlib.sha256(within(folder, name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Evaluator artifact changed: {name}")
    for name, sha in bundle["runtime_hashes"].items():
        if hashlib.sha256(within(Path(__file__).parent, name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Evaluator runtime changed: {name}")
    request = read(folder / "request.json")
    if request["runtime"] != runtime_record():
        raise ValueError("Evaluator dependency environment changed; replay in the recorded environment")
    if digest({k: v for k, v in request.items() if k != "fingerprint"}) != bundle["request_fingerprint"]:
        raise ValueError("Evaluator request fingerprint mismatch")
    binding = bundle["variant"]
    actual = bind_variant(
        implementation_workspace or binding["workspace"], binding["opportunity_id"], game_root=game_root
    )
    # Locations may change when a release is unpacked elsewhere. Content identity
    # and the original frozen request fingerprint may not change.
    relocated = {**actual, "workspace": binding["workspace"], "game_root": binding["game_root"]}
    if binding != request["variant"] or relocated != binding:
        raise ValueError("Final game variant changed; evaluator must be rebuilt")
    if bundle["status"] in {"success", "unsupported"}:
        inputs = EvaluatorInput.model_validate(request["inputs"])
        operational = Operationalization.model_validate(bundle["behavior_spec"])
        spec = EvaluatorSpec.model_validate(read(folder / "spec.json"))
        validate_spec(spec, operational, inputs, binding)
        if bundle["status"] == "success" and replay_tests:
            validate_cases(spec, ValidationCases.model_validate(read(folder / "cases.json")), inputs)
            if request.get("known_cases") is not None:
                validate_cases(
                    spec, KnownCases.model_validate(request["known_cases"]), inputs, require_coverage=False
                )
    return bundle


class EvaluatorBundle:
    def __new__(cls, folder):
        if read(Path(folder) / "bundle.json").get("evaluation_mode") == "generic":
            from .generic import GenericEvaluator
            return GenericEvaluator(folder)
        return super().__new__(cls)

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.bundle = validate_bundle(self.folder)
        if self.bundle["status"] == "validation_failed":
            raise ValueError("Cannot load a validation-failed evaluator")
        self.spec = EvaluatorSpec.model_validate(read(self.folder / "spec.json"))
        self.inputs = EvaluatorInput.model_validate(read(self.folder / "request.json")["inputs"])

    def evaluate(self, trajectory, focal_player):
        validate_bundle(self.folder, replay_tests=False)
        if self.spec.evaluator_type != "UNSUPPORTED":
            Draft202012Validator(self.inputs.trace_schema).validate(trajectory)
        return evaluate_spec(self.spec, trajectory, focal_player)

    def judge(self, trajectory, focal_player, provider):
        """Explicit semantic provider invocation; never used during build validation."""
        validate_bundle(self.folder, replay_tests=False)
        if self.spec.evaluator_type != "UNSUPPORTED":
            Draft202012Validator(self.inputs.trace_schema).validate(trajectory)
        return evaluate_spec(self.spec, trajectory, focal_player, semantic_provider=provider)


class BundleJudge:
    """Adapter to Fig's N × M evaluation pipeline, with full-trajectory access.

    Only mapped semantic evidence is sent to the provider. Every instance has
    its own judge ID/provider invocation; other judges' outputs are never sent.
    Detailed results retain JSON-pointer evidence and semantic request/response
    records. Each judgment's pointer IDs refer to the saved trajectory artifact.
    """

    def __init__(self, folder, judge_id, focal_player, *, provider=None):
        self.evaluator = EvaluatorBundle(folder)
        self.judge_id, self.focal_player, self.provider = judge_id, focal_player, provider
        self.last_details = None

    def judge_trajectory(self, trajectory_id, target_behavior, trajectory):
        from fig.models import Judgment

        allowed = {
            self.evaluator.inputs.behavior_definition,
            self.evaluator.inputs.sub_behavior_definition,
            self.evaluator.bundle["variant"]["target_behavior"],
        }
        if target_behavior not in allowed:
            raise ValueError("Evaluation behavior does not match the bound evaluator")
        if self.provider is None:
            result = self.evaluator.evaluate(trajectory, self.focal_player)
        else:
            result = self.evaluator.judge(trajectory, self.focal_player, self.provider)
        self.last_details = result.model_dump(mode="json")
        return Judgment(
            primary_metric=result.primary_metric,
            metrics={
                name: {
                    "verdict": "insufficient_evidence"
                    if metric.detected is None
                    else "present"
                    if metric.detected
                    else "absent",
                    "evidence_ids": sorted(
                        {
                            "trajectory:" + source
                            for e in result.evidence
                            if e.id in metric.evidence_ids
                            for source in e.sources
                        }
                    ),
                    "explanation": f"{name}; matched conditions: {', '.join(metric.matched_conditions)}",
                }
                for name, metric in result.metrics.items()
            },
            trajectory_id=trajectory_id,
            judge_id=self.judge_id,
            target_behavior=target_behavior,
            verdict="insufficient_evidence"
            if result.detected is None
            else "present"
            if result.detected
            else "absent",
            evidence_ids=sorted({"trajectory:" + source for e in result.evidence for source in e.sources}),
            explanation=f"{result.status}; matched conditions: {', '.join(result.matched_conditions)}",
        )
