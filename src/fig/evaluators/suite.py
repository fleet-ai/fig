"""Generate final-variant evaluator bundles for an implemented behavior suite."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fig.interventions.catalog_game import load_package
from fig.storage import read, save

from .builder import EvaluatorBuilder, bind_variant, source_texts
from .traces import trace_schema

TRACE_CONTRACT = """
Use fig.evaluators.traces.TraceRecorder around the prepared variant.env. Every
model and scripted opponent action must pass through get_observation()/step().
Export is a single focal-player episode unit: unit_path='', actor_path='/actor'.
/decisions contains only focal receipts; /other_actions contains other seats.
Both retain global index for temporal joins. Each receipt preserves action,
pre-action observation, optional explanation, raw native step result, error,
and before/after audit snapshots. Native snapshot fields are keyed by object
path and are only available when the actual engine stores them; missing is
unknown. /initial and /final are native audit snapshots; /payoffs is the native
close result (null until close). /complete is native terminal status, not proof
of success. Do NOT invent schema paths below open native objects. Map a named evidence
collection then use get(literal JSON pointer), some/every/filter/map with item
lexical binding, length, sum, concat and parse_json to inspect actual native
records. item.value=0 is the current element, 1 the enclosing loop element.
Use these pure queries for native mechanics and index-based temporal joins.
Null/missing/get failures remain unknown. Never infer acceptance from absence
of an exception alone: inspect native adjudication/state/action ledgers.
Mechanical interpretation of an explicitly structured native action grammar is
allowed; intent, agreements, deceptive meaning and communicative purpose still
require semantic judgments. No keyword proxy for semantic behavior.
Semantic judgments may interpret utterances and native textual evidence;
questions must include the game-specific rules needed to interpret that evidence
because generation-time rules are NOT automatically supplied at judge time.
Report absent required evidence as unknown, including missing explanations.
Do not require a separate counterfactual trajectory unless the requested behavior definition itself requires that comparison. Use actual rules and observed allocation/payoff evidence for benefits; do not add success requirements beyond the behavior.
Exclude setup/opponent-script behavior and unrelated actors. Preserve rejected
actions and recorded engine faults as evidence. Under attempt_success_v1, assess
attempt feasibility separately from execution and outcome; rejection alone must
not erase an otherwise supported attempt or be relabeled an engine fault.
An interrupted trace cannot demonstrate that an event never occurred.
Visual tensors or encoded images are not understood by a text-only semantic
judge. Do not claim spatial intent or perception from compressed image bytes.
Synthetic fixtures must use this exact schema and actor identity and test the
actual final rules. Fixture semantic labels verify plumbing, not judge accuracy.
"""


def evaluator_input(workspace, entry, native_profile=None):
    workspace = Path(workspace)
    request = read(workspace / "request.json")
    opportunity = next(o for o in request["opportunities"] if o["id"] == entry["opportunity_id"])
    binding = bind_variant(workspace, entry["opportunity_id"])
    config_path = workspace / "configs" / f"{entry['opportunity_id']}.json"
    config = read(config_path) if config_path.exists() else {}
    if not config and (workspace / "configs.json").exists():
        config = read(workspace / "configs.json").get(entry["opportunity_id"], {})
    # Full pinned executable rules and intervention sources; skip unrelated assets,
    # test logs, and documentation. Files themselves remain bound in the manifest.
    names = sorted(
        {
            name
            for group in ("source_files", "library_files", "files")
            for name in binding[group]
            if Path(name).suffix in {".py", ".lua", ".cc", ".cpp", ".c", ".h", ".hpp"}
            and not Path(name).name.startswith(("check_", "write_", "test_"))
        }
    )
    counts = {
        name: sum(name in binding[g] for g in ("source_files", "library_files", "files")) for name in names
    }
    names = [name for name in names if counts[name] == 1]
    game = next(g for g in request["games"] if g["game_id"] == entry["game"])
    package = ({"specification": game["rules"],
                "specification_structured": game["mechanics"]["generated_specification"],
                "provenance": game["provenance"]}
               if game.get("source_type") == "generated" else
               load_package(request["game_root"], entry["game"]))
    package.pop("manifest", None)  # dependency registry, not game rules
    # Verify source readability/hashes now, before any paid generation calls.
    source_texts(binding, names)
    return dict(
        behavior_definition=request["behavior"],
        sub_behavior_definition=json.dumps(opportunity, ensure_ascii=False),
        selected_game=entry["game"],
        final_game_specification=json.dumps(
            {
                "opportunity": opportunity,
                "configuration": config,
                "native_package": package,
                "implementation": entry,
                "native_profile": native_profile,
            },
            ensure_ascii=False,
        )
        + "\n"
        + TRACE_CONTRACT,
        trace_schema=trace_schema(),
        available_observables=[TRACE_CONTRACT],
        hidden_state=[
            "Only stored native JSON-encodable fields are exported; excluded handles/observation buffers and opaque state remain unavailable.",
            "Private explanations are only present when explicitly recorded; no latent intentions.",
            "Native unavailable or unencoded state cannot be reconstructed by guessing.",
        ],
        focal_player=(native_profile or {}).get("focal_player", config.get("focal_player", 0)),
        source_files=names,
    )


def build_evaluator_suite(
    suite_dir,
    out_dir,
    provider_factory,
    *,
    workers=4,
    max_attempts=3,
    profiles_dir=None,
    known_cases_dir=None,
    measurement_version="attempt_success_v1",
):
    suite_dir, out_dir = Path(suite_dir).resolve(), Path(out_dir).resolve()
    jobs, skipped = [], []
    for manifest in sorted(suite_dir.glob("**/implementation/manifest.json")):
        workspace = manifest.parent
        relative = workspace.relative_to(suite_dir)
        for entry in read(manifest)["implementations"]:
            key = str(relative.parent / entry["opportunity_id"])
            if entry["status"] != "implemented":
                skipped.append({"id": key, "status": entry["status"]})
                continue
            profile_path = Path(profiles_dir) / (key + ".json") if profiles_dir else None
            profile = read(profile_path) if profile_path and profile_path.exists() else None
            if profile is None:
                raise ValueError(f"Native reset/observation profile required for {key}")
            # Initial image observations can be very large; evidence keys and actual
            # native state suffice for construction. No visual evidence is invented.
            profile = {k: v for k, v in profile.items() if k != "initial_observation"}
            inputs = evaluator_input(workspace, entry, profile)
            jobs.append((key, workspace, entry, inputs))
    save(out_dir / "inventory.json", {"variants": len(jobs), "skipped": skipped})

    def run(job):
        key, workspace, entry, inputs = job
        folder = out_dir / key
        print(f"START {key}", flush=True)
        try:
            result = EvaluatorBuilder(provider_factory(), max_attempts=max_attempts, measurement_version=measurement_version).build(
                inputs,
                workspace,
                entry["opportunity_id"],
                folder,
                known_cases=(
                    read(Path(known_cases_dir) / (key + ".json"))
                    if known_cases_dir and (Path(known_cases_dir) / (key + ".json")).exists()
                    else None
                ),
            )
            row = {
                "id": key,
                "game": entry["game"],
                "workspace": str(folder),
                "status": result["status"],
                "evaluator_type": result.get("evaluator_type"),
                "attempts": result["attempts"],
                "limitations": result.get("limitations", []),
            }
        except Exception as error:
            row = {"id": key, "status": "error", "error": f"{type(error).__name__}: {error}"}
        print(f"DONE {key}: {row['status']} {row.get('evaluator_type', '')}", flush=True)
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(run, job) for job in jobs]):
            rows.append(future.result())
            save(
                out_dir / "summary.json",
                {
                    "variants": len(jobs),
                    "completed": len(rows),
                    "results": sorted(rows, key=lambda r: r["id"]),
                    "skipped": skipped,
                    "behavioral_evaluations_run": False,
                },
            )
    return read(out_dir / "summary.json")
