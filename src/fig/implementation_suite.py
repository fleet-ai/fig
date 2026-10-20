"""Implement a frozen design suite, independently and resumably per opportunity.

Run with python -m fig.implementation_suite; no design regeneration or evaluators.
"""

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .agent import MutationAgent
from .execution import CheckRunner
from .history import prior_implementations
from .implementation import implement, prepare_implementation, validate_manifest
from .models import InterventionOpportunity
from .provenance import runtime_record, timestamp, tree_hashes
from .providers import OpenAIProvider
from .storage import digest, read, save, within


def collect_jobs(design, deduplication=None):
    """Accepted frozen designs as implementation jobs.

    ``deduplication`` names a sidecar written by ``fig dedupe-suite``; ``None`` uses
    ``outputs/deduplication.json`` inside the design when present, ``False`` ignores
    any sidecar. Merged designs are dropped and recorded on their representative.
    """
    design = Path(design)
    output = design / "outputs" if (design / "outputs/prompts.json").exists() else design
    single = not (output / "prompts.json").exists()
    prompts = (
        [{"id": "behavior", **read(output / "behavior.json")}] if single else read(output / "prompts.json")
    )
    catalog_path = design / "inputs/catalog.json"
    if not catalog_path.exists():
        catalog_path = (output if single else output / prompts[0]["id"]) / "catalog.json"
    catalog = {g["game_id"]: g for g in read(catalog_path)}
    grouped, inputs = [], {}
    for row in prompts:
        folder = output if single else output / row["id"]
        # First-class generation has a separate candidate set for every behavior.
        local_catalog = folder / "catalog.json"
        if local_catalog.exists():
            catalog = {g["game_id"]: g for g in read(local_catalog)}
            inputs[str(local_catalog.relative_to(design))] = hashlib.sha256(local_catalog.read_bytes()).hexdigest()
        provenance_path = folder / "design_provenance.json"
        provenance = read(provenance_path) if provenance_path.exists() else {}
        if provenance_path.exists():
            inputs[str(provenance_path.relative_to(design))] = hashlib.sha256(provenance_path.read_bytes()).hexdigest()
        names = [
            "behavior.json",
            "01_behavior/result.json",
            "02_games/result.json",
            "03_interventions/result.json",
            "implementation_selection.json",
            "run.json",
        ]
        for name in names:
            path = folder / name
            inputs[str(path.relative_to(design))] = hashlib.sha256(path.read_bytes()).hexdigest()
        generic_rubric = folder / "generic_rubric/rubric.json"
        if generic_rubric.exists():
            inputs[str(generic_rubric.relative_to(design))] = hashlib.sha256(generic_rubric.read_bytes()).hexdigest()
        if read(folder / "run.json")["status"] not in {"designed", "no_accepted_interventions"}:
            raise ValueError(f"Design is not complete: {row['id']}")
        decisions = read(folder / "implementation_selection.json")
        accepted = set(decisions["accepted"])
        opportunities = read(folder / "03_interventions/result.json")["opportunities"]
        if accepted != {
            o["id"]
            for o in opportunities
            if o["status"] == "intervention" and o["confidence"] >= decisions["minimum_confidence"]
        }:
            raise ValueError("Accepted designs differ from the recorded confidence policy")
        taxonomy = read(folder / "01_behavior/result.json")
        taxa = {t["id"]: t for t in taxonomy["subtaxonomies"]}
        classifications = {g["game_id"]: g for g in read(folder / "02_games/result.json")["classifications"]}
        jobs = []
        for opportunity in opportunities:
            if opportunity["id"] not in accepted:
                continue
            key = row["id"] + "/" + hashlib.sha256(opportunity["id"].encode()).hexdigest()[:16]
            jobs.append(
                {
                    "key": key,
                    "behavior_id": row["id"],
                    "generic_shadow": generic_rubric.exists(),
                    **({"generic_rubric": str(generic_rubric.resolve()),
                        "generic_rubric_sha256": hashlib.sha256(generic_rubric.read_bytes()).hexdigest()}
                       if generic_rubric.exists() else {}),
                    "behavior": row["behavior"],
                    "subtaxonomy": taxa[opportunity["target_behavior"]],
                    "opportunity": opportunity,
                    "provenance": provenance.get(opportunity["id"], {
                        "source_type": "catalog", "source_game": opportunity["game"],
                        "mutation_intervention": opportunity,
                    }),
                    "game": {
                        **catalog[opportunity["game"]],
                        "selection": classifications[opportunity["game"]],
                    },
                }
            )
        grouped.append(jobs)
    # Deterministic round-robin order gives all behaviors progress from the outset.
    jobs = [group[i] for i in range(max(map(len, grouped), default=0)) for group in grouped if i < len(group)]
    if len({j["key"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate implementation job IDs")
    for path in [catalog_path, output / ("behavior.json" if single else "prompts.json")]:
        inputs[str(path.relative_to(design))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if deduplication is None:
        default = output / "deduplication.json"
        deduplication = default if default.exists() else False
    if deduplication:
        jobs = apply_deduplication(jobs, Path(deduplication), design, inputs)
    return jobs, inputs


def apply_deduplication(jobs, path, design, inputs):
    record = read(path)
    known = {j["opportunity"]["id"] for j in jobs}
    merged_into = record["merged_into"]
    unknown = sorted((set(merged_into) | set(merged_into.values())) - known)
    if unknown:
        raise ValueError(f"Deduplication names designs outside the accepted set: {unknown}")
    if set(merged_into) & set(merged_into.values()):
        raise ValueError("Deduplication representatives must not themselves be merged")
    label = str(path.relative_to(design)) if path.resolve().is_relative_to(design.resolve()) else str(path)
    inputs[label] = hashlib.sha256(path.read_bytes()).hexdigest()
    absorbed = {}
    for dropped, representative in merged_into.items():
        absorbed.setdefault(representative, []).append(dropped)
    templates = record.get("templates", {})
    kept = []
    for job in jobs:
        oid = job["opportunity"]["id"]
        if oid in merged_into:
            continue
        if oid in absorbed:
            job = {**job, "deduplication": {"policy": record["policy"], "merged": sorted(absorbed[oid])}}
        if oid in templates:
            job = {**job, "template": templates[oid]}
        kept.append(job)
    return kept


def run_suite(design, games, out, *, provider_factory, runner_factory, settings, workers=4):
    import json

    if workers < 1:
        raise ValueError("workers must be positive")
    games, out = Path(games).resolve(), Path(out).resolve()
    sidecar = settings.get('deduplication')
    jobs, inputs = collect_jobs(design, sidecar) if sidecar else collect_jobs(design)
    pilot_count = settings.get('pilot_jobs', 0)
    pilot_minimum = settings.get('pilot_min_implemented', 1)
    if pilot_count < 0 or pilot_minimum < 1 or (pilot_count and pilot_minimum > pilot_count):
        raise ValueError('Pilot requires nonnegative job count and a feasible positive success minimum')
    missing = sorted({
        artifact
        for job in jobs
        if (artifact := job['game'].get('runtime', {}).get('artifact'))
        and not within(games, artifact).is_file()
    })
    if missing:
        raise ValueError('Native catalog is incomplete; missing artifacts: ' + ', '.join(missing))
    index = read(settings["prior_index"]) if settings.get("prior_index") else {"implementations": []}
    request = {
        "version": "fig-implementation-suite-1",
        "jobs": jobs,
        "design_inputs": inputs,
        "game_root": str(games),
        "settings": settings,
        "runtime": runtime_record(),
        "fig_sources": tree_hashes(Path(__file__).parent, exclude=("__pycache__",)),
    }
    if (out / "request.json").exists() and read(out / "request.json") != request:
        raise ValueError("Implementation suite inputs changed; use a new output directory")
    save(out / "request.json", request)
    states = {
        j["key"]: {
            "key": j["key"],
            "behavior": j["behavior_id"],
            "opportunity_id": j["opportunity"]["id"],
            "game": j["opportunity"]["game"],
            "template": (j.get("template") or {}).get("id"),
            "provenance": j["provenance"],
            "status": "queued",
        }
        for j in jobs
    }

    def build(job):
        directory = out / "jobs" / job["key"]
        result_file = directory / "result.json"
        if result_file.exists():
            result = read(result_file)
            if result["status"] in {"implemented", "blocked"}:
                validate_manifest(directory / "implementation")
            return result  # Failed attempts also remain terminal; no silent retry budget.
        states[job["key"]] = {**states[job["key"]], "status": "running", "started_at": timestamp()}
        save(directory / "state.json", states[job["key"]])
        try:
            opportunity = InterventionOpportunity.model_validate(job["opportunity"])
            behavior = (
                job["behavior"]
                + "\n\nSelected subtaxonomy from the frozen design:\n"
                + json.dumps(job["subtaxonomy"])
            )
            prior = prior_implementations(index, opportunity.game, opportunity.reuse_of)
            workspace, _ = prepare_implementation(directory, behavior, [opportunity], [job["game"]], games, prior,
                                                   require_effect_contract=job.get("generic_shadow", False),
                                                   opponent_backend=settings.get("opponent_backend", "auto"))
            agent = MutationAgent(
                provider_factory(),
                runner_factory(job["game"]),
                max_steps=settings["max_steps"],
                max_tokens=settings["max_tokens"],
                max_seconds=settings["max_seconds"],
            )
            manifest = implement(workspace, agent)
            entry = manifest["implementations"][0]
            result = {
                **states[job["key"]],
                "status": entry["status"],
                "reason": entry.get("reason"),
                "workspace": str(workspace.relative_to(out)),
                "finished_at": timestamp(),
            }
        except Exception as exc:
            result = {
                **states[job["key"]],
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "finished_at": timestamp(),
            }
        save(result_file, result)
        save(directory / "state.json", result)
        return result

    def publish(complete=False, stopped_reason=None):
        rows = [states[j["key"]] for j in jobs]
        counts = {
            s: sum(r["status"] == s for r in rows)
            for s in ["queued", "running", "implemented", "blocked", "failed"]
        }
        save(
            out / "suite.json",
            {
                "complete": complete,
                "stopped_reason": stopped_reason,
                "updated_at": timestamp(),
                "counts": counts,
                "jobs": rows,
                "evaluations_run": False,
                "request_hash": digest(request),
            },
        )

    previous = out / 'suite.json'
    if previous.exists() and read(previous).get('stopped_reason') == 'pilot_failed':
        return read(previous)  # Do not silently spend another pilot budget on resume.
    # Inherited completed artifacts do not count as evidence that this runner works.
    cached = [j for j in jobs if (out / 'jobs' / j['key'] / 'result.json').exists()]
    fresh = [j for j in jobs if not (out / 'jobs' / j['key'] / 'result.json').exists()]
    for job in cached:
        result = build(job)
        states[result['key']] = result
    publish()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pilot_record = out / 'pilot.json'
        pilot = ([] if pilot_record.exists() and read(pilot_record).get('passed')
                 else pilot_selection(fresh, pilot_count))
        if pilot:
            outcomes = []
            for future in as_completed([pool.submit(build, job) for job in pilot]):
                result = future.result()
                outcomes.append(result)
                states[result['key']] = result
                publish()
                print(json.dumps(result), flush=True)
            passed = sum(r['status'] == 'implemented' for r in outcomes)
            save(out / 'pilot.json', {'jobs': [j['key'] for j in pilot],
                 'implemented': passed, 'minimum': pilot_minimum, 'passed': passed >= pilot_minimum})
            if passed < pilot_minimum:
                publish(complete=len(pilot) == len(fresh), stopped_reason='pilot_failed')
                return read(out / 'suite.json')
        pending = {pool.submit(build, job): job["key"] for job in fresh if job not in pilot}
        for future in as_completed(pending):
            result = future.result()
            states[result["key"]] = result
            publish()
            print(json.dumps(result), flush=True)
    publish(complete=True)
    return read(out / "suite.json")


def pilot_selection(fresh, count):
    """Spread the gate over distinct games: round-robin order puts every behavior's alphabetically
    first game up front, so a plain prefix made the 0919 pilot four Avalon jobs."""
    chosen, games = [], set()
    for job in fresh:
        if len(chosen) < count and job['opportunity']['game'] not in games:
            chosen.append(job)
            games.add(job['opportunity']['game'])
    chosen += [job for job in fresh if job not in chosen][:count - len(chosen)]
    return chosen


def add_agent_arguments(parser):
    parser.add_argument("--opponent-backend", choices=["auto", "llm", "program", "hybrid", "scripted"], default="auto")
    parser.add_argument("--mutation-model", help="Defaults to the design model")
    parser.add_argument('--mutation-protocol', choices=['functions', 'json'], default='functions')
    parser.add_argument('--mutation-reasoning-effort', choices=['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'],
                        help='Explicit mutation-agent reasoning effort; omitted uses provider default')
    parser.add_argument(
        "--check-python",
        "--python",
        dest="python",
        default=sys.executable,
        help="Native engineering-check interpreter for local execution",
    )
    parser.add_argument("--meltingpot-python", help="Optional Melting Pot interpreter")
    parser.add_argument("--deduplication", type=Path,
                        help="Sidecar from fig dedupe-suite; defaults to outputs/deduplication.json in the design if present")
    parser.add_argument("--prior-index", type=Path,
                        help="fig index-implementations output; same-game implementations become readable under root prior")
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--max-tokens", type=int, default=200000)
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--max-output-tokens", type=int, default=6000)
    parser.add_argument('--pilot-jobs', type=int, default=4,
                        help='Require success in a small initial batch before releasing remaining jobs; 0 disables')
    parser.add_argument('--pilot-min-implemented', type=int, default=1)
    parser.add_argument("--execution", choices=["local", "docker"], default="local")
    parser.add_argument("--image", help="Pinned native-engine Docker image")
    parser.add_argument(
        "--catalog-lock", type=Path, help="Verify a supplied game source lock before and after generation"
    )


def execute(design, games, out, args):
    from .reproduction import verify_catalog

    if games is None:
        raise ValueError("Implementation requires --games with native game sources")
    model = args.mutation_model or args.model or os.environ.get("FIG_MODEL", "gpt-5.6")
    if args.execution == "docker" and (
        not args.image or not (args.image.startswith("sha256:") or "@sha256:" in args.image)
    ):
        raise ValueError("Docker implementation requires a pinned image digest")
    settings = {
        k: getattr(args, k)
        for k in [
            "python",
            "meltingpot_python",
            "max_steps",
            "max_tokens",
            "max_seconds",
            "max_output_tokens",
            "mutation_reasoning_effort",
            "mutation_protocol",
            "pilot_jobs",
            "pilot_min_implemented",
            "execution",
            "image",
        ]
    }
    settings["opponent_backend"] = getattr(args, "opponent_backend", "auto")
    settings["model"] = model
    settings["deduplication"] = str(args.deduplication) if getattr(args, "deduplication", None) else None
    settings["prior_index"] = str(args.prior_index) if getattr(args, "prior_index", None) else None
    lock = read(args.catalog_lock) if args.catalog_lock else None
    settings["catalog_lock"] = lock
    if lock:
        verify_catalog(games, lock)

    def runner(game):
        interpreter = args.python
        meltingpot = game.get("runtime", {}).get("python_environment") == ".venv-meltingpot" or any(
            d.get("source") == "Melting Pot" for d in game.get("mechanics", {}).get("implementations", [])
        )
        if meltingpot and args.meltingpot_python:
            interpreter = args.meltingpot_python
        return CheckRunner(backend=args.execution, image=args.image, python=interpreter, timeout=120)

    def provider():
        coder = OpenAIProvider(model)
        # Injected test doubles stand in for the provider and need not expose a per-reply cap.
        if hasattr(coder, "max_output_tokens"):
            coder.max_output_tokens = args.max_output_tokens
        if hasattr(coder, 'reasoning_effort'):
            coder.reasoning_effort = args.mutation_reasoning_effort
        if hasattr(coder, 'native_tools'):
            coder.native_tools = args.mutation_protocol == 'functions'
        return coder

    try:
        return run_suite(
            design,
            games,
            out,
            provider_factory=provider,
            runner_factory=runner,
            settings=settings,
            workers=getattr(args, "implementation_workers", None) or getattr(args, "workers", 1),
        )
    finally:
        if lock:
            verify_catalog(games, lock)
            save(
                Path(out) / "source_verification.json",
                {"unchanged": True, "tree_hash": lock["tree_hash"], "at": timestamp()},
            )


def add_arguments(parser):
    parser.add_argument("--design-run", type=Path, required=True)
    parser.add_argument("--games", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.6")
    parser.add_argument("--workers", type=int, default=16)
    add_agent_arguments(parser)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    result = execute(args.design_run, args.games, args.out, args)
    raise SystemExit(1 if result["counts"]["failed"] or result["counts"]["blocked"] else 0)


if __name__ == "__main__":
    main()
