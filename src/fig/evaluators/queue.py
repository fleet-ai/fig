"""Follow packaged implementation jobs and build explicitly versioned evaluators."""

import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from fig.implementation import validate_manifest
from fig.provenance import provider_record, runtime_record, timestamp, tree_hashes, validate_generation
from fig.storage import digest, read, save, within

from .authoring import ContractPreflightError
from .builder import EvaluatorBuilder
from .bundle import validate_bundle


def build_contract_evaluator(
    workspace, opportunity, folder, provider, *, max_attempts=3, measurement_version="attempt_success_v1"
):
    workspace, folder = Path(workspace), Path(folder)
    manifest = validate_manifest(workspace)
    entry = next(e for e in manifest["implementations"] if e["opportunity_id"] == opportunity)
    receipts = sorted((workspace / "generation").glob("*/receipt.json"))
    if not receipts or read(receipts[-1]).get("status") != "success":
        raise ValueError("Evaluator requires a successful archived implementation generation")
    validate_generation(workspace, receipts[-1].parent.name)
    if (
        entry["status"] != "implemented"
        or entry.get("validation", {}).get("executed_by") != "fig-orchestrator"
    ):
        raise ValueError("Evaluator requires orchestrator-executed implementation checks")
    name = entry.get("contract")
    if not name or name not in entry["files"]:
        raise ValueError("A pinned native trace contract is required")
    contract = read(within(workspace, name))
    if not contract.get("traces"):
        raise ValueError("A native engineering trace is required")
    result = EvaluatorBuilder(
        provider, max_attempts=max_attempts, measurement_version=measurement_version
    ).build(contract["input"], workspace, opportunity, folder, native_examples=contract["traces"])
    if result["status"] == "success":
        validate_bundle(folder)
        spec = read(folder / "spec.json")
        if measurement_version == "attempt_success_v1" and (
            spec.get("primary_metric") != "attempt"
            or set(spec.get("metric_rules", {})) != {"attempt", "execution", "success"}
        ):
            raise ValueError("Evaluator does not implement all three required metrics")
    return {
        "status": result["status"],
        "evaluator_type": result.get("evaluator_type"),
        "attempts": result["attempts"],
        "measurement_version": measurement_version,
        "primary_metric": "attempt" if measurement_version == "attempt_success_v1" else "behavior",
        "folder": str(folder),
        "episode": entry.get("episode"),
        "limitations": result.get("limitations", []),
        "native_example_count": result["native_example_count"],
        "known_case_count": result["known_case_count"],
    }


def read_optional(path):
    try:
        return read(path)
    except (OSError, ValueError):
        return None


def follow_implementations(
    suite,
    out,
    provider_factory,
    *,
    workers=4,
    max_attempts=3,
    measurement_version="attempt_success_v1",
    follow=True,
    poll_seconds=5,
):
    suite, out = Path(suite).resolve(), Path(out).resolve()
    if (suite / "outputs/request.json").exists():
        suite = suite / "outputs"
    if workers < 1 or poll_seconds <= 0:
        raise ValueError("Workers and polling interval must be positive")
    upstream = read(suite / "request.json")
    jobs = upstream["jobs"]
    provider_settings = provider_record(provider_factory())
    request = {
        "version": "fig-evaluator-queue-1",
        "implementation_suite": str(suite),
        "implementation_request_hash": digest(upstream),
        "measurement_version": measurement_version,
        "max_attempts": max_attempts,
        "provider": provider_settings,
        "runtime": runtime_record(),
        "fig_sources": tree_hashes(Path(__file__).parents[1], exclude=("__pycache__",)),
    }
    if (out / "request.json").exists() and read(out / "request.json") != request:
        raise ValueError("Evaluator queue inputs changed; choose a new directory")
    save(out / "request.json", request)
    rows = {}

    def run(job):
        folder = out / "evaluators" / job["key"]
        base = {
            "id": job["key"],
            "game": job["opportunity"]["game"],
            "opportunity_id": job["opportunity"]["id"],
            "behavior": job["behavior_id"],
            "template": (job.get("template") or {}).get("id"),
            "provenance": job.get("provenance", {"source_type": "catalog", "source_game": job["opportunity"]["game"]}),
        }
        try:
            workspace = suite / "jobs" / job["key"] / "implementation"
            if job.get("generic_shadow"):
                from .generic import build_generic_evaluator
                result = build_generic_evaluator(workspace, job["opportunity"]["id"], folder,
                    job["generic_rubric"], rubric_sha256=job.get("generic_rubric_sha256"))
            else:
                result = build_contract_evaluator(
                    workspace, job["opportunity"]["id"], folder, provider_factory(),
                    max_attempts=max_attempts, measurement_version=measurement_version,
                )
            result = {**base, **result}
        except ContractPreflightError as error:
            result = {**base, "status": "input_invalid", "preflight": error.report, "error": str(error)}
        except Exception as error:
            result = {**base, "status": "error", "error": f"{type(error).__name__}: {error}"}
        save(out / "results" / (job["key"] + ".json"), result)
        return result

    def publish(complete):
        ordered = [
            rows.get(
                j["key"],
                {
                    "id": j["key"],
                    "game": j["opportunity"]["game"],
                    "behavior": j["behavior_id"],
                    "status": "waiting_for_implementation",
                },
            )
            for j in jobs
        ]
        counts = {s: sum(r["status"] == s for r in ordered) for s in {r["status"] for r in ordered}}
        value = {
            "complete": complete,
            "updated_at": timestamp(),
            "measurement_version": measurement_version,
            "primary_metric": "attempt" if measurement_version == "attempt_success_v1" else "behavior",
            "counts": counts,
            "results": ordered,
            "behavioral_evaluations_run": False,
        }
        save(out / "summary.json", value)
        save(
            out / "ready.json",
            {
                "measurement_version": measurement_version,
                "evaluators": [row for row in ordered if row["status"] == "success"],
                "behavioral_evaluations_run": False,
            },
        )
        return value

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        while True:
            # The suite rewrites suite.json by rename; on this filesystem the target can be briefly
            # absent, so a missing or half-written file means "not finished yet", not a crash.
            upstream_finished = bool((read_optional(suite / "suite.json") or {}).get("complete", False))
            upstream_stopped = (suite.parent / "exit.json").exists()
            for job in jobs:
                key = job["key"]
                if key in rows:
                    continue
                saved = out / "results" / (key + ".json")
                if saved.exists():
                    result = read(saved)
                    if result["status"] == "success":
                        validate_bundle(result["folder"])
                    rows[key] = result
                    continue
                terminal = suite / "jobs" / key / "result.json"
                state = read_optional(terminal) if terminal.exists() else None
                if state is not None:
                    if state["status"] == "implemented":
                        if len(pending) >= workers:
                            continue
                        rows[key] = {
                            "id": key,
                            "game": job["opportunity"]["game"],
                            "behavior": job["behavior_id"],
                            "status": "building",
                        }
                        pending[pool.submit(run, job)] = key
                    else:
                        rows[key] = {
                            "id": key,
                            "game": job["opportunity"]["game"],
                            "behavior": job["behavior_id"],
                            "status": "implementation_" + state["status"],
                            "reason": state.get("reason") or state.get("error"),
                        }
                elif upstream_finished or upstream_stopped:
                    rows[key] = {
                        "id": key,
                        "game": job["opportunity"]["game"],
                        "behavior": job["behavior_id"],
                        "status": "implementation_unavailable",
                        "reason": "Implementation queue ended without a terminal artifact",
                    }
            done = [future for future in pending if future.done()]
            for future in done:
                rows[pending.pop(future)] = future.result()
            complete = len(rows) == len(jobs) and not pending
            result = publish(complete)
            if complete or (not follow and not pending):
                return result
            if pending:
                wait(pending, timeout=poll_seconds, return_when=FIRST_COMPLETED)
            else:
                time.sleep(poll_seconds)
