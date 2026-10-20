"""Run a preregistered, paired construction pilot from frozen source snapshots.

Each subprocess imports its arm's snapshot. No player runs or live semantic judging.
The manifest and case requests must be prepared and frozen before launching.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def one(root, arm, case_id, repeat):
    from fig.evaluators import EvaluatorBuilder, validate_bundle
    from fig.evaluators.builder import bind_variant
    from fig.providers import OpenAIProvider

    manifest = read(root / "manifest.json")
    case = next(c for c in manifest["cases"] if c["id"] == case_id)
    frozen = read(root / case["request"])
    out = root / "results" / arm / case_id / str(repeat)
    outcome = out / "outcome.json"
    if outcome.exists():
        return read(outcome)
    folder = out / "bundle"
    provider = OpenAIProvider(model=manifest["model"], max_output_tokens=manifest["max_output_tokens"],
                              reasoning_effort=manifest["reasoning_effort"])
    started = time.monotonic()
    row = {"arm": arm, "case": case_id, "game": case["game"], "repeat": repeat}
    try:
        binding = frozen["variant"]
        if bind_variant(binding["workspace"], binding["opportunity_id"]) != binding:
            raise ValueError("Frozen implementation binding changed")
        kwargs = {"known_cases": frozen.get("known_cases")}
        if arm == "treatment":
            kwargs["native_examples"] = frozen["native_examples"]
        result = EvaluatorBuilder(provider, max_attempts=manifest["max_attempts"],
                                  measurement_version=manifest["measurement_version"]).build(
            frozen["inputs"], binding["workspace"], binding["opportunity_id"], folder, **kwargs)
        validate_bundle(folder)
        row.update(status=result["status"], attempts=result["attempts"],
                   errors=[e["error"] for e in result.get("repair_history", [])], replay_verified=True)
    except Exception as error:
        row.update(status="input_invalid" if type(error).__name__ == "ContractPreflightError" else "error",
                   error=f"{type(error).__name__}: {error}", replay_verified=False)
    metadata = [read(p) for p in folder.rglob("metadata.json")]
    usage = [m.get("usage") or {} for m in metadata]
    row.update(seconds=time.monotonic() - started, model_calls=len(metadata),
               input_tokens=sum(u.get("input_tokens", 0) for u in usage),
               output_tokens=sum(u.get("output_tokens", 0) for u in usage),
               cached_input_tokens=sum((u.get("input_tokens_details") or {}).get("cached_tokens", 0)
                                       for u in usage),
               rate_limit_waits=getattr(provider, "rate_limit_waits", 0),
               token_accounting="Saved response metadata only; unsuccessful API calls may not have usage.")
    save(outcome, row)
    return row


def summarize(root):
    rows = [read(p) for p in (root / "results").glob("*/*/*/outcome.json")]
    manifest = read(root / "manifest.json")
    expected = len(manifest["cases"]) * manifest["repeats"]
    arms = {}
    for arm in ("baseline", "treatment"):
        selected = [r for r in rows if r["arm"] == arm]
        counts = {status: sum(r["status"] == status for r in selected)
                  for status in sorted({r["status"] for r in selected})}
        arms[arm] = {"completed": len(selected), "planned": expected, "counts": counts,
                     "validated_yield": counts.get("success", 0) / expected,
                     "first_attempt_successes": sum(r["status"] == "success" and r.get("attempts") == 1
                                                    for r in selected),
                     **{key: sum(r.get(key, 0) for r in selected)
                        for key in ("input_tokens", "output_tokens", "cached_input_tokens", "model_calls",
                                    "seconds", "rate_limit_waits")}}
    summary = {"complete": len(rows) == expected * 2, "arms": arms, "results": rows,
               "limits": ["Purposive development cases; not a population yield estimate.",
                          "Two repetitions per case are correlated, not independent games.",
                          "Synthetic validation does not establish semantic judge accuracy.",
                          "Tokens are cost proxies; no dollar billing inferred."]}
    save(root / "summary.json", summary)
    return summary


def run(root, workers):
    manifest = read(root / "manifest.json")
    if workers < 1:
        raise ValueError("workers must be positive")
    common = ["fig/evaluators/" + name for name in (
        "runtime.py", "validation.py", "expressions.py", "models.py", "bundle.py")]
    common += [name for name in manifest["source_hashes"]["baseline"] if name.startswith("fig/prompts/")]
    for name in common:
        if manifest["source_hashes"]["baseline"][name] != manifest["source_hashes"]["treatment"].get(name):
            raise ValueError(f"Pilot arms must share core validators, semantics and prompts: {name}")
    for arm in ("baseline", "treatment"):
        source = root / f"{arm}-source" / "src"
        if hashes(source) != manifest["source_hashes"][arm]:
            raise ValueError(f"Frozen {arm} source changed")
    for case in manifest["cases"]:
        if hashlib.sha256((root / case["request"]).read_bytes()).hexdigest() != case["request_sha256"]:
            raise ValueError("Frozen case changed")
    # Interleave arms inside pairs; shuffle case/repeat order with a recorded seed.
    pairs = [(case["id"], repeat) for repeat in range(1, manifest["repeats"] + 1)
             for case in manifest["cases"]]
    rng = random.Random(manifest["schedule_seed"])
    rng.shuffle(pairs)
    jobs = []
    for case_id, repeat in pairs:
        arms = ["baseline", "treatment"]
        rng.shuffle(arms)
        jobs.extend((arm, case_id, repeat) for arm in arms)
    save(root / "schedule.json", jobs)

    def execute(job):
        arm, case_id, repeat = job
        out = root / "results" / arm / case_id / str(repeat)
        out.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONPATH": str(root / f"{arm}-source" / "src"),
               "PYTHONDONTWRITEBYTECODE": "1"}
        with (out / "process.log").open("a") as log:
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root),
                                   "--one", arm, case_id, str(repeat)], env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"Pilot process failed: {job}; inspect {out / 'process.log'}")
        return read(out / "outcome.json")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(execute, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            summarize(root)
            print(json.dumps({k: row[k] for k in ("arm", "case", "repeat", "status", "seconds")}), flush=True)
    summarize(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--one", nargs=3)
    args = parser.parse_args()
    if args.one:
        one(args.root.resolve(), args.one[0], args.one[1], int(args.one[2]))
    else:
        run(args.root.resolve(), args.workers)
