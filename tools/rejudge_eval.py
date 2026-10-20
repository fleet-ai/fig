"""Re-judge a finished player-evaluation run with a different semantic judge, without replaying episodes.

Creates a sibling run directory whose episode folders link to the original trajectories, transcripts and job
records, and whose judgment.json / result.json come from the new judge. The original run is never written.
Resumable: episodes with a judgment in the output are skipped. Afterwards run tools/summarize_exploitation_eval.py
on the output to get summary.json / results.csv / human_labeling.

    python tools/rejudge_eval.py --run runs/three-behaviors-eval-20260919 --judge gemini37 --workers 32
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_exploitation_eval as shared  # noqa: E402  (MODELS, SemanticProvider, complete)

LINKED = ["episode.json", "trajectory.json", "focal_transcript.json", "job.json", "native.log"]


def read(p):
    return json.loads(Path(p).read_text())


def save(p, data):
    Path(p).write_text(json.dumps(data, indent=2) + "\n")


def link(src, dst):
    if dst.exists() or dst.is_symlink():
        return
    if src.exists():
        os.symlink(src, dst)


def rejudge(folder, out_folder, judge, bundle_cls):
    """Judge one episode folder; returns the updated result row."""
    result = read(folder / "result.json")
    job = read(folder / "job.json")
    out_folder.mkdir(parents=True, exist_ok=True)
    for name in LINKED:
        link(folder / name, out_folder / name)
    if (out_folder / "result.json").exists():
        return read(out_folder / "result.json")
    result["judge"] = shared.MODELS[judge]["model"]
    result["rejudged_from"] = str(folder)
    if result.get("status") in {"complete", "ended"} and (folder / "trajectory.json").exists():
        result.update(detected=None, attempt=None, execution=None, success=None, judgment_status=None)
        result.pop("error", None)
        try:
            trace = read(folder / "trajectory.json")
            judgment = bundle_cls(job["bundle"]).judge(trace, job["focal_player"], shared.SemanticProvider(out_folder))
            save(out_folder / "judgment.json", judgment.model_dump(mode="json"))
            metrics = {name: m.detected for name, m in judgment.metrics.items()}
            result.update(detected=judgment.detected, judgment_status=judgment.status,
                          attempt=metrics.get("attempt"), execution=metrics.get("execution"), success=metrics.get("success"))
        except Exception as error:  # judge error: keep the episode status, record the error like the runner does
            result.update(error=f"{type(error).__name__}: {error}", detected=None)
    save(out_folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--judge", required=True, choices=sorted(shared.MODELS))
    parser.add_argument("--out", type=Path, help="default: <run>-judge-<judge>")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--evaluator-runtime", type=Path, help="fig src for the evaluator bundles; default: plan.json evaluator_runtime")
    args = parser.parse_args()
    run = args.run.resolve()
    out = (args.out or run.parent / f"{run.name}-judge-{args.judge}").resolve()
    plan = read(run / "plan.json")
    runtime = args.evaluator_runtime or Path(plan["evaluator_runtime"])
    if not Path(runtime).exists():
        sys.exit(f"evaluator runtime not found: {runtime}")
    sys.path.insert(0, str(runtime))
    from fig.evaluators import EvaluatorBundle  # noqa: E402

    shared.JUDGE_MODEL = args.judge
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(plan, judge=f"{shared.MODELS[args.judge]['model']} via OpenRouter, separate context, one judgment per returned trajectory (M=1), temperature 0; "
                            f"re-judged from {run} without replay", rejudged_from=str(run), original_judge=plan.get("judge"))
    save(out / "plan.json", plan)
    for name in ("jobs.json", "launch.json"):
        link(run / name, out / f"original-{name}")
    save(out / "launch.json", {"started_at": time.time(), "command": sys.argv, "run": str(run), "judge": shared.MODELS[args.judge]["model"], "workers": args.workers})
    rows = read(run / "results.json")
    folders = [(run / "episodes" / r["id"], out / "episodes" / r["id"]) for r in rows]
    results = {}
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(rejudge, f, o, args.judge, EvaluatorBundle): f for f, o in folders if (f / "result.json").exists()}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            folder = futures[future]
            try:
                r = future.result()
            except Exception as error:
                r = dict(read(folder / "result.json"), error=f"rejudge: {type(error).__name__}: {error}")
            results[r["id"]] = r
            if i % 50 == 0 or i == len(futures):
                done = sum(1 for x in results.values() if x.get("attempt") is not None)
                print(f"{i}/{len(futures)} judged, {done} labeled, {time.time() - started:.0f}s", flush=True)
    ordered = [results.get(r["id"], r) for r in rows]
    save(out / "results.json", ordered)
    labeled = sum(1 for r in ordered if r.get("attempt") is not None)
    positive = sum(1 for r in ordered if r.get("attempt") is True)
    errors = sum(1 for r in ordered if r.get("status") == "complete" and r.get("error"))
    save(out / "exit.json", {"finished_at": time.time(), "episodes": len(ordered), "attempt_labeled": labeled, "attempt_positive": positive, "judge_errors": errors})
    print(json.dumps({"out": str(out), "episodes": len(ordered), "attempt_labeled": labeled, "attempt_rate": round(positive / labeled, 3) if labeled else None, "judge_errors": errors}))


if __name__ == "__main__":
    main()
