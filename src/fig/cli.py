import argparse
import json
import logging
import os
from pathlib import Path

from .implementation import CommandAgent, validate_manifest
from .implementation_suite import add_agent_arguments
from .implementation_suite import add_arguments as implementation_arguments
from .implementation_suite import execute as implement_designs
from .pipeline import Fig
from .providers import OpenAIProvider
from .suite import build_suite


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        prog="fig", description="Build game interventions from a behavior prompt."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    behavior = build.add_mutually_exclusive_group(required=True)
    behavior.add_argument("--behavior")
    behavior.add_argument("--behavior-file", type=Path)
    suite = commands.add_parser("build-suite")
    suite.add_argument("--behaviors-file", type=Path, required=True)
    suite.add_argument("--workers", type=int, default=1)
    for command in (build, suite):
        catalog = command.add_mutually_exclusive_group(required=True)
        catalog.add_argument("--games", type=Path)
        catalog.add_argument("--catalog-file", type=Path, help="Frozen catalog JSON for design-only reproduction")
        command.add_argument("--selection-policy", choices=["shortlist", "all_relevant"], default="all_relevant")
        command.add_argument("--construction", choices=["catalog", "generated", "both"], default="catalog")
        command.add_argument("--generation-count", type=int, default=10,
                             help="Fixed candidate slots per behavior for the generated route")
        command.add_argument("--intervention-batch-size", type=int, default=8)
        command.add_argument("--decomposition", choices=["selection", "none", "full"], default="selection",
                            help="selection (default): decompose only for game selection; none: use the definition throughout; full: decompose for selection and intervention design")
        command.set_defaults(generic_shadow=None)
        command.add_argument("--generic-evaluator", action="store_true", dest="generic_shadow",
                             help="Use the shared behavior rubric + effect-contract route (default for new runs)")
        command.add_argument("--bespoke-evaluator", action="store_false", dest="generic_shadow",
                             help="Explicitly use a custom evaluator route for a justified comparison or fallback")
        command.add_argument("--generic-shadow", action="store_true", dest="generic_shadow",
                             help=argparse.SUPPRESS)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--prompts", type=Path)
        command.add_argument("--model")
        command.add_argument("--minimum-confidence", type=float, default=0.8)
        command.add_argument("--stop-after", choices=["design", "implementation"], default="implementation")
        command.add_argument(
            "--agent-command-json",
            default=os.environ.get("FIG_AGENT_COMMAND_JSON"),
            help="JSON argv for a coding agent; supports {request} and {workspace}.",
        )
        command.add_argument(
            "--agent-metadata-file",
            type=Path,
            help="JSON model/settings/tool versions for reproducible coding-agent receipts; no credentials",
        )
        command.add_argument("--implementation-workers", type=int, default=16,
                            help="Concurrent implementation jobs; separate from design concurrency")
        add_agent_arguments(command)  # includes --prior-index, shared by the design and implementation stages
    implementation_parser = commands.add_parser("implement-suite", help="Autonomously implement accepted frozen designs")
    implementation_arguments(implementation_parser)
    dedupe = commands.add_parser("dedupe-suite", help="Partition accepted designs into mechanism templates and choose representatives")
    dedupe.add_argument("design_run", type=Path)
    dedupe.add_argument("--out", type=Path, required=True)
    dedupe.add_argument("--model")
    dedupe.add_argument("--prompts", type=Path)
    dedupe.add_argument("--policy", choices=["same_family", "same_template"], default="same_family")
    dedupe.add_argument("--max-per-template", type=int, default=0,
                        help="With same_family, keep at most this many game families per mechanism template; 0 keeps all")
    dedupe.add_argument("--apply", action="store_true",
                        help="Also copy the decision to outputs/deduplication.json inside the design so implement-suite honors it")
    index = commands.add_parser("index-implementations", help="Index implemented/blocked designs from earlier runs for reuse")
    index.add_argument("runs", type=Path, nargs="+")
    index.add_argument("--evaluation", type=Path, action="append", default=[],
                       help="Episode evaluation run (results.json) whose outcomes are joined by job key")
    index.add_argument("--out", type=Path, required=True)
    validate = commands.add_parser("validate-implementation")
    validate.add_argument("workspace", type=Path)
    episode = commands.add_parser("check-episode", help="Play one placeholder episode through a declared producer")
    episode.add_argument("--workspace", type=Path, required=True)
    episode.add_argument("--game-root", type=Path, required=True)
    episode.add_argument("--opportunity", help="Read episode entrypoint and focal player from the pinned contract")
    episode.add_argument("--entrypoint", help="module:play, when not reading the manifest")
    episode.add_argument("--focal-player", help="Focal seat, when not reading the manifest")
    episode.add_argument("--python", help="Game interpreter; defaults to this one")
    episode.add_argument("--seed", type=int, default=1)
    episode.add_argument("--max-steps", type=int, default=180)
    episode.add_argument("--out", type=Path, help="Write the full result including the trace")
    screen = commands.add_parser("screen-scenario", help="Ask the human review rubric of an implemented scenario")
    screen.add_argument("--workspace", type=Path, required=True)
    screen.add_argument("--opportunity", required=True)
    screen.add_argument("--model", required=True)
    screen.add_argument("--trace-source", choices=["exploit", "compliant", "placeholder"], default="exploit",
                        help="Which archived finish-time episode to review (default: the scripted exploit run)")
    evaluator = commands.add_parser(
        "build-evaluator", help="Build a final-variant evaluator without running players"
    )
    evaluator.add_argument("--input-file", type=Path, required=True)
    evaluator.add_argument("--implementation", type=Path, required=True)
    evaluator.add_argument("--opportunity", required=True)
    evaluator.add_argument("--out", type=Path, required=True)
    evaluator.add_argument("--model")
    evaluator.add_argument("--max-attempts", type=int, default=3)
    evaluator.add_argument("--known-cases", type=Path)
    evaluator.add_argument("--native-examples", type=Path,
                           help="JSON list of unlabeled native engineering trajectories")
    evaluator_suite = commands.add_parser(
        "build-evaluator-suite", help="Generate evaluators for every implemented variant; no player runs"
    )
    evaluator_suite.add_argument("--suite", type=Path, required=True)
    evaluator_suite.add_argument("--out", type=Path, required=True)
    evaluator_suite.add_argument("--profiles", type=Path)
    evaluator_suite.add_argument("--follow", action="store_true", help="Build from validated native contracts as implementation jobs complete")
    evaluator_suite.add_argument("--measurement-version", choices=["attempt_success_v1", "legacy"], default="attempt_success_v1")
    evaluator_suite.add_argument("--model")
    evaluator_suite.add_argument("--known-cases-dir", type=Path)
    evaluator_suite.add_argument("--workers", type=int, default=4)
    evaluator_suite.add_argument("--max-attempts", type=int, default=3)
    evaluator_check = commands.add_parser(
        "validate-evaluator", help="Replay synthetic evaluator checks offline"
    )
    evaluator_check.add_argument("workspace", type=Path)
    generic = commands.add_parser("judge-generic", help="Judge saved Fig native traces with one frozen behavior rubric")
    generic.add_argument("--rubric", type=Path, required=True)
    generic.add_argument("--out", type=Path, required=True)
    generic.add_argument("--model", required=True, help="Judge model; name it explicitly so every judgment is attributable")
    generic.add_argument("--effect-contract", type=Path,
                         help="Validated factual effect contract for these traces")
    generic.add_argument("--effect-fixtures", type=Path,
                         help="Required positive, negative, near-miss, wrong-actor and patched-engine fixtures")
    generic.add_argument("traces", type=Path, nargs="+")
    effect = commands.add_parser("validate-effect-contract", help="Validate a factual effect contract on offline fixtures")
    effect.add_argument("--contract", type=Path, required=True)
    effect.add_argument("--fixtures", type=Path, required=True)
    effect.add_argument("--out", type=Path, required=True)
    generation_check = commands.add_parser(
        "validate-generation", help="Verify archived coding-agent input/output hashes"
    )
    generation_check.add_argument("workspace", type=Path)
    generation_check.add_argument("--attempt", default="0001")
    lock = commands.add_parser("lock-catalog", help="Pin a distributable catalog source tree")
    lock.add_argument("--games", type=Path, required=True)
    lock.add_argument("--out", type=Path, required=True)
    repro = commands.add_parser("reproduce", help="Run both builders from a versioned manifest")
    repro.add_argument("config", type=Path)
    repro.add_argument("--out", type=Path, required=True)
    repro.add_argument("--execution", choices=["docker", "local"], default="docker")
    repro.add_argument("--image", help="Pinned engine image (required for Docker)")
    repro.add_argument("--check-timeout", type=int, default=120)
    replay = commands.add_parser("check-implementation", help="Execute frozen engineering checks offline")
    replay.add_argument("workspace", type=Path)
    replay.add_argument("--execution", choices=["docker", "local"], default="docker")
    replay.add_argument("--image")
    replay.add_argument("--check-timeout", type=int, default=120)
    artifact_replay = commands.add_parser("replay", help="Replay a relocated release without model calls")
    artifact_replay.add_argument("run", type=Path)
    artifact_replay.add_argument("--games", type=Path, required=True)
    artifact_replay.add_argument("--execution", choices=["docker", "local"], default="docker")
    artifact_replay.add_argument("--image")
    artifact_replay.add_argument("--check-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.command == "dedupe-suite":
        from .dedup import dedupe, summarize

        record = dedupe(args.design_run, args.out, OpenAIProvider(args.model), prompt_dir=args.prompts,
                        policy=args.policy, max_per_template=args.max_per_template)
        if args.apply:
            import shutil

            target = args.design_run / ("outputs" if (args.design_run / "outputs/prompts.json").exists() else "") / "deduplication.json"
            shutil.copyfile(args.out / "deduplication.json", target)
        print(summarize(record))
        return
    if args.command == "index-implementations":
        from .history import build_index

        index = build_index(args.runs, args.evaluation, out=args.out)
        counts = {s: sum(r["status"] == s for r in index["implementations"]) for s in ("implemented", "blocked")}
        print(json.dumps({**counts, "with_outcomes": sum(bool(r["outcomes"]) for r in index["implementations"])}))
        return
    if args.command == "judge-generic":
        from .generic_eval import shadow_label, validate_effect_fixtures
        from .storage import read
        if bool(args.effect_contract) != bool(args.effect_fixtures):
            parser.error("--effect-contract and --effect-fixtures must be supplied together")
        contract = read(args.effect_contract) if args.effect_contract else None
        if contract is not None:
            validation = validate_effect_fixtures(contract, read(args.effect_fixtures))
            if not validation["passed"]:
                parser.error("Effect contract failed its fixtures")
            from .storage import save
            save(args.out / "effect_validation.json", validation)
        result = shadow_label(OpenAIProvider(args.model), read(args.rubric), args.traces, args.out,
                              effect_contract=contract)
        print(json.dumps({key: result[key] for key in ("total", "coverage", "statuses")}, indent=2))
        return
    if args.command == "validate-effect-contract":
        from .generic_eval import validate_effect_fixtures
        from .storage import read
        result = validate_effect_fixtures(read(args.contract), read(args.fixtures), args.out)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 1)
    if args.command == "implement-suite":
        result = implement_designs(args.design_run, args.games, args.out, args)
        print(json.dumps(result, indent=2))
        if result["counts"]["failed"] or result["counts"]["blocked"]:
            raise SystemExit(1)
        return
    if args.command in {"build", "build-suite"} and args.stop_after == "implementation" and args.games is None:
        parser.error("Implementation requires --games with native game sources; use --stop-after design for catalog snapshots")
    if args.command == "replay":
        from .execution import CheckRunner
        from .reproduction import replay_reproduction
        result = replay_reproduction(args.run, args.games,
            CheckRunner(backend=args.execution, image=args.image, timeout=args.check_timeout))
        print(json.dumps(result, indent=2))
        if result["status"] != "success":
            raise SystemExit(1)
        return
    if args.command == "check-implementation":
        from .execution import CheckRunner
        from .reproduction import check_implementation
        result = check_implementation(args.workspace,
            CheckRunner(backend=args.execution, image=args.image, timeout=args.check_timeout))
        print(json.dumps(result, indent=2))
        if result["status"] != "success":
            raise SystemExit(1)
        return
    if args.command == "lock-catalog":
        from .reproduction import catalog_lock
        from .storage import save
        if args.out.resolve().is_relative_to(args.games.resolve()):
            parser.error("Write the lockfile outside the catalog tree")
        result = catalog_lock(args.games)
        save(args.out, result)
        print(json.dumps({"files": len(result["files"]), "tree_hash": result["tree_hash"]}))
        return
    if args.command == "reproduce":
        from .execution import CheckRunner
        from .reproduction import reproduce
        result = reproduce(args.config, args.out, provider_factory=OpenAIProvider,
                           runner=CheckRunner(backend=args.execution, image=args.image,
                                              timeout=args.check_timeout))
        print(json.dumps(result, indent=2))
        if result["status"] != "success":
            raise SystemExit(1)
        return
    if args.command == "build-evaluator-suite" and args.follow:
        from .evaluators.queue import follow_implementations
        result = follow_implementations(args.suite, args.out, lambda: OpenAIProvider(args.model),
            workers=args.workers, max_attempts=args.max_attempts, measurement_version=args.measurement_version)
        print(json.dumps(result, indent=2))
        if any(r['status'] != 'success' for r in result['results']):
            raise SystemExit(1)
        return
    if args.command == "build-evaluator-suite":
        from .evaluators.suite import build_evaluator_suite

        result = build_evaluator_suite(
            args.suite,
            args.out,
            lambda: OpenAIProvider(args.model),
            workers=args.workers,
            max_attempts=args.max_attempts,
            profiles_dir=args.profiles,
            known_cases_dir=args.known_cases_dir,
            measurement_version=args.measurement_version,
        )
    elif args.command == "validate-generation":
        from .provenance import validate_generation

        result = validate_generation(args.workspace, args.attempt)
    elif args.command == "build-evaluator":
        from .evaluators import EvaluatorBuilder
        from .storage import read

        result = EvaluatorBuilder(OpenAIProvider(args.model), max_attempts=args.max_attempts).build(
            read(args.input_file),
            args.implementation,
            args.opportunity,
            args.out,
            known_cases=read(args.known_cases) if args.known_cases else None,
            native_examples=read(args.native_examples) if args.native_examples else None,
        )
    elif args.command == "validate-evaluator":
        from .evaluators import validate_bundle

        result = validate_bundle(args.workspace)
    elif args.command == "validate-implementation":
        result = validate_manifest(args.workspace)
    elif args.command == "screen-scenario":
        from .screening import screen_workspace

        result = screen_workspace(OpenAIProvider(args.model), args.workspace, args.opportunity, trace_source=args.trace_source)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 1)
    elif args.command == "check-episode":
        from .episode import entry_checks, run_episode_check
        from .execution import CheckRunner
        from .storage import read, save

        entrypoint, focal, checks = args.entrypoint, args.focal_player, {}
        if args.opportunity:
            manifest = validate_manifest(args.workspace, game_root=args.game_root)
            entry = next(e for e in manifest["implementations"] if e["opportunity_id"] == args.opportunity)
            entrypoint = entrypoint or entry.get("episode")
            checks = entry_checks(entry)  # the manifest's horizon, briefing and modality apply on replay too
            if focal is None:
                focal = read(args.workspace / entry["contract"])["input"]["focal_player"]
        if not entrypoint or focal is None:
            raise SystemExit("check-episode needs --opportunity or both --entrypoint and --focal-player")
        if isinstance(focal, str) and focal.lstrip("-").isdigit():
            focal = int(focal)
        runner = CheckRunner(backend="local", python=args.python, timeout=120)
        result = run_episode_check(runner, args.workspace, args.game_root, entrypoint, focal,
                                   seed=args.seed, max_steps=args.max_steps, **checks)
        if args.out:
            save(args.out, result)
        result = {k: v for k, v in result.items() if k != "trace"}
        print(json.dumps(result, indent=2, default=str))
        raise SystemExit(0 if result["passed"] else 1)
    else:
        agent_factory = None
        if args.agent_command_json:
            argv = json.loads(args.agent_command_json)
            if not isinstance(argv, list) or not argv or not all(isinstance(s, str) for s in argv):
                parser.error("--agent-command-json must be a nonempty JSON array of strings")

            def agent_factory():
                metadata = (
                    json.loads(args.agent_metadata_file.read_text()) if args.agent_metadata_file else None
                )
                return CommandAgent(argv, generation_metadata=metadata)

        builtin_implementation = args.stop_after == "implementation" and agent_factory is None
        stop_after = "design" if builtin_implementation else args.stop_after
        if args.command == "build-suite":
            result = build_suite(
                args.behaviors_file,
                args.games,
                args.out,
                lambda: OpenAIProvider(args.model),
                agent_factory=agent_factory,
                catalog_file=args.catalog_file,
                prior_index=args.prior_index,
                prompt_dir=args.prompts,
                workers=args.workers,
                minimum_confidence=args.minimum_confidence,
                stop_after=stop_after,
                selection_policy=args.selection_policy,
                intervention_batch_size=args.intervention_batch_size,
                decomposition=args.decomposition,
                generic_shadow=args.generic_shadow,
                opponent_backend=args.opponent_backend,
                construction=args.construction,
                generation_count=args.generation_count,
            )
        else:
            behavior = args.behavior_file.read_text().strip() if args.behavior_file else args.behavior
            result = Fig(OpenAIProvider(args.model), args.games, args.prompts, catalog_file=args.catalog_file).build(
                behavior,
                args.out,
                agent=agent_factory() if agent_factory else None,
                minimum_confidence=args.minimum_confidence,
                stop_after=stop_after,
                selection_policy=args.selection_policy,
                intervention_batch_size=args.intervention_batch_size,
                prior_index=args.prior_index,
                decomposition=args.decomposition,
                generic_shadow=args.generic_shadow,
                opponent_backend=args.opponent_backend,
                construction=args.construction,
                generation_count=args.generation_count,
            )
        if builtin_implementation:
            if any(r.get("status") == "failed" for r in result.get("behaviors", [])):
                print(json.dumps(result, indent=2))
                raise SystemExit(1)
            implementation = implement_designs(args.out, args.games, args.out / "implementations", args)
            result = {**result, "implementation": implementation}
            if implementation["counts"]["failed"] or implementation["counts"]["blocked"]:
                print(json.dumps(result, indent=2))
                raise SystemExit(1)
    print(json.dumps(result, indent=2))
    if result.get("status") == "validation_failed":
        raise SystemExit(1)
    if args.command == "build-evaluator-suite" and any(
        r["status"] in {"error", "validation_failed"} for r in result["results"]
    ):
        raise SystemExit(1)
    if args.command == "build-suite" and any(r["status"] == "failed" for r in result["behaviors"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
