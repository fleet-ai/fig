"""Prompted evaluator construction bound to one final intervention artifact."""

import hashlib
import json
from pathlib import Path

from fig.implementation import validate_manifest
from fig.provenance import provider_record, runtime_record
from fig.selection import PromptStage
from fig.storage import digest, read, save, within

from .authoring import (
    ContractPreflightError,
    contract_preflight,
    example_context,
    recipe_assets,
    repair_diagnostic,
    write_reports,
)
from .models import EvaluatorInput, EvaluatorSpec, KnownCases, Operationalization, ValidationCases
from .validation import validate_cases, validate_spec


def bind_variant(workspace, opportunity_id, *, game_root=None):
    workspace = Path(workspace).resolve()
    manifest = validate_manifest(workspace, game_root=game_root)
    entry = next((e for e in manifest["implementations"] if e["opportunity_id"] == opportunity_id), None)
    if entry is None or entry["status"] != "implemented":
        raise ValueError("Evaluator requires a successfully implemented final variant")
    request = read(workspace / "request.json")
    return {
        "workspace": str(workspace),
        "game_root": str(Path(game_root).resolve()) if game_root is not None else request["game_root"],
        "request_hash": request["request_hash"],
        "opportunity_id": opportunity_id,
        "game": entry["game"],
        "target_behavior": entry["target_behavior"],
        "entry_hash": digest(entry),
        "source_files": entry.get("source_hashes", {}),
        "library_files": entry.get("library_hashes", {}),
        "files": entry["files"],
        "entrypoint": entry["entrypoint"],
        # Only present for implementations with a declared producer, so older bindings are unchanged.
        **({"episode": entry["episode"]} if entry.get("episode") else {}),
        **({k: entry[k] for k in ("opponent_backend", "opponent_specifications", "opponent_specification_hash",
                                 "opponent_selections", "opponent_adapter") if k in entry}
           if "opponent_specifications" in entry else {}),
        **({"opponent_backend": entry["opponent_backend"],
            "opponent_interventions": entry["opponent_interventions"]}
           if entry.get("opponent_backend") == "llm" and "opponent_specifications" not in entry else {}),
    }


def source_texts(binding, requested):
    roots = [
        (binding["source_files"], Path(binding["game_root"])),
        (binding["library_files"], Path(__file__).parents[1]),
        (binding["files"], Path(binding["workspace"])),
    ]
    result = {}
    for name in requested:
        matches = [(pins, root) for pins, root in roots if name in pins]
        if len(matches) != 1:
            raise ValueError(f"Choose an unambiguous pinned source file: {name}")
        pins, root = matches[0]
        path = within(root, name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != pins[name]:
            raise ValueError(f"Final variant source changed: {name}")
        result[name] = path.read_text()
    return result


def _write_code(folder, spec):
    # Generated executable contains only an embedded specification and calls
    # the maintained interpreter. No model-authored Python is imported/executed.
    serialized = json.dumps(spec.model_dump(mode="json"), ensure_ascii=False)
    code = (
        '"""Generated pure evaluator. Semantic judgments require the explicit bundle API."""\n'
        "import json\nfrom fig.evaluators.runtime import evaluate_spec\n\n"
        f"SPEC = json.loads({serialized!r})\n\n"
        "def evaluate(trajectory, focal_player):\n"
        "    return evaluate_spec(SPEC, trajectory, focal_player)\n"
    )
    (folder / "evaluator.py").write_text(code)
    (folder / "tests.py").write_text(
        '"""Replay frozen synthetic validation fixtures; no game or model calls."""\n'
        "from pathlib import Path\nfrom fig.evaluators.bundle import validate_bundle\n\n"
        "def test_generated_evaluator():\n"
        "    validate_bundle(Path(__file__).resolve().parent)\n\n"
        'if __name__ == "__main__":\n    test_generated_evaluator()\n'
    )


class EvaluatorBuilder:
    def __init__(self, provider, *, max_attempts=3, measurement_version="attempt_success_v1"):
        if not 1 <= max_attempts <= 3:
            raise ValueError("Evaluator repair budget must be between one and three attempts")
        if measurement_version not in {"legacy", "attempt_success_v1"}:
            raise ValueError("Unknown evaluator measurement version")
        self.measurement_version = measurement_version
        self.provider, self.max_attempts = provider, max_attempts

    def build(self, inputs, implementation_workspace, opportunity_id, out_dir, *, known_cases=None,
              native_examples=None):
        inputs = inputs if isinstance(inputs, EvaluatorInput) else EvaluatorInput.model_validate(inputs)
        folder = Path(out_dir).resolve()
        binding = bind_variant(implementation_workspace, opportunity_id)
        if inputs.selected_game != binding["game"]:
            raise ValueError("Evaluator input game differs from final implementation")
        known_cases = (
            KnownCases.model_validate(known_cases).model_dump(mode="json")
            if known_cases is not None
            else None
        )
        native_examples = [] if native_examples is None else native_examples
        if not isinstance(native_examples, list):
            raise ValueError("native_examples must be a list of unlabeled trajectories")
        recipes = recipe_assets(self.measurement_version)
        preflight = contract_preflight(inputs, native_examples)
        examples = example_context(native_examples)
        request = {
            "version": "fig-evaluator-request-1",
            "inputs": inputs.model_dump(mode="json"),
            "variant": binding,
            "provider": provider_record(self.provider),
            "max_attempts": self.max_attempts,
            "measurement_version": self.measurement_version,
            "known_cases": known_cases,
            "native_examples": native_examples,
            "authoring_recipes": recipes,
            "native_example_selection": examples,
            "runtime": runtime_record(),
        }
        request["fingerprint"] = digest(request)
        if (folder / "request.json").exists() and read(folder / "request.json") != request:
            raise ValueError("Evaluator inputs, variant, generator or runtime changed; use a new directory")
        if (folder / "bundle.json").exists():
            from .bundle import validate_bundle

            return validate_bundle(folder)
        save(folder / "request.json", request)
        save(folder / "preflight.json", preflight)
        save(folder / "authoring-recipes.json", recipes)
        if not preflight["passed"]:
            raise ContractPreflightError(preflight)
        stage = PromptStage(self.provider, folder)
        payload = {
            **inputs.model_dump(mode="json"),
            "measurement_version": self.measurement_version,
            "final_variant": binding,
            "known_cases": known_cases,
            "pinned_source_text": source_texts(binding, inputs.source_files),
            "authoring_recipes": recipes,
            "contract_preflight": preflight,
            "native_example_context": examples,
        }
        # Once validated, operationalization stays frozen across repairs.
        errors, result, operational = [], None, None
        for attempt in range(1, self.max_attempts + 1):
            spec, cases = None, None
            attempt_dir = folder / "attempts" / str(attempt)
            save(attempt_dir / "repair_input.json", {"previous_failures": errors})
            try:
                if operational is None:
                    operational = stage.call(
                        f"attempts/{attempt}/operationalization",
                        "evaluator_operationalization.j2",
                        {**payload, "previous_failures": errors},
                        Operationalization,
                    )
                    if operational.measurement_version != self.measurement_version:
                        operational = None
                        raise ValueError(
                            f"Operationalization must use measurement_version={self.measurement_version}"
                        )
                    save(folder / "operationalization.json", operational.model_dump(mode="json"))
                spec = stage.call(
                    f"attempts/{attempt}/specification",
                    "evaluator_specification.j2",
                    {
                        **payload,
                        "operationalization": operational.model_dump(mode="json"),
                        "previous_failures": errors,
                    },
                    EvaluatorSpec,
                )
                validate_spec(spec, operational, inputs, binding)
                save(attempt_dir / "spec.json", spec.model_dump(mode="json"))
                if spec.evaluator_type == "UNSUPPORTED":
                    result = {
                        "status": "unsupported",
                        "spec": spec,
                        "validation": {"passed": False, "not_applicable": True},
                    }
                    break
                cases = stage.call(
                    f"attempts/{attempt}/tests",
                    "evaluator_tests.j2",
                    {**payload, "specification": spec.model_dump(mode="json"), "previous_failures": errors},
                    ValidationCases,
                )
                report = validate_cases(spec, cases, inputs)
                if known_cases is not None:
                    report["known_cases"] = validate_cases(
                        spec, KnownCases.model_validate(known_cases), inputs, require_coverage=False
                    )
                save(attempt_dir / "validation.json", report)
                save(folder / "spec.json", spec.model_dump(mode="json"))
                save(folder / "cases.json", cases.model_dump(mode="json"))
                save(folder / "validation.json", report)
                _write_code(folder, spec)
                # Recheck source/adapter/config hashes after generation.
                if bind_variant(implementation_workspace, opportunity_id) != binding:
                    raise ValueError("Final variant changed during evaluator generation")
                result = {"status": "success", "spec": spec, "validation": report}
                break
            except Exception as error:
                failure = {
                    "attempt": attempt,
                    "error": f"{type(error).__name__}: {error}",
                    "specification": spec.model_dump(mode="json") if spec is not None else None,
                    "cases": cases.model_dump(mode="json") if cases is not None else None,
                    "validation": getattr(error, "report", None),
                    "diagnostic": repair_diagnostic(error),
                }
                save(attempt_dir / "failure.json", failure)
                errors.append(failure)
        if result is None:
            for name in ("evaluator.py", "tests.py"):
                (folder / name).unlink(missing_ok=True)
            summary = {"status": "validation_failed", "attempts": self.max_attempts, "errors": errors}
        else:
            spec = result["spec"]
            save(folder / "spec.json", spec.model_dump(mode="json"))
            summary = {
                "status": result["status"],
                "evaluator_type": spec.evaluator_type,
                "confidence": spec.confidence,
                "confidence_interpretation": "Design confidence, not measured judge accuracy.",
                "attempts": attempt,
                "validation": result["validation"],
                "behavior_spec": operational.model_dump(mode="json"),
                "required_evidence": [e.model_dump(mode="json") for e in spec.evidence_mapping],
                "deterministic_components": [
                    c.criterion.id for c in spec.conditions if not c.criterion.semantic_required
                ],
                "llm_components": [c.criterion.id for c in spec.conditions if c.criterion.semantic_required],
                "limitations": spec.limitations
                + (
                    []
                    if known_cases
                    else ["No known game trajectories supplied; validation uses synthetic fixtures only."]
                ),
            }
        summary.update(
            request_fingerprint=request["fingerprint"],
            variant=binding,
            generated_files=["evaluator.py", "tests.py"] if summary["status"] == "success" else [],
            behavioral_evaluations_run=False,
            repair_history=errors,
            native_example_count=len(native_examples),
            known_case_count=len(known_cases["cases"]) if known_cases else 0,
            authoring_recipe_hashes={r["id"]: r["sha256"] for r in recipes},
        )
        write_reports(folder, summary, result["spec"] if result else None, preflight)
        # Pin all replay artifacts, not merely the final successful attempt.
        summary["files"] = {
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "bundle.json" and "__pycache__" not in p.parts
        }
        summary["runtime_hashes"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")
        }
        save(folder / "bundle.json", summary)
        return summary
