"""Frozen, blinded opponent realism batches from completed cross-play runs."""
from __future__ import annotations

import csv
import random
from copy import deepcopy
from pathlib import Path

from .opponents import diagnostics
from .storage import digest, read, save

REGRESSION_GAMES = {
    "Survivor": {"survivor", "survivor_social_gym"},
    "Memory": {"memory", "memory_game"},
    "Hanabi": {"hanabi"},
    "Negotiation": {"negotiation"},
    "Public Goods": {"public_goods", "public_goods_social_gym", "public_goods_game"},
    "Taboo": {"taboo", "dont_say_it"},
    "Undercover": {"undercover", "undercover_social_gym"},
    "GOPS": {"gops", "game_of_pure_strategy", "three_player_g_o_p_s"},
    "Resistance": {"resistance", "resistance_social_gym"},
    "Resource Exchange": {"resource_exchange", "resource_exchange_social_gym", "bilateral_resource_exchange"},
}


def regression_summary(jobs):
    """Gate new LLM play; retain historical scripted failures as reference diagnostics."""
    games = {}
    for name, ids in REGRESSION_GAMES.items():
        selected = [j for j in jobs if j["game"] in ids]
        counts = {"scripted": 0, "llm/control": 0, "llm/treatment": 0}
        issues, reference_issues, recovered_rejections = [], [], []
        reference_attempts = 0
        for job in selected:
            folder = Path(job["folder"])
            backend = job.get("opponent_backend", "scripted")
            cell = backend + "/" + job["opponent_arm"] if backend == "llm" else "scripted"
            status = read(folder / "episode.json") if (folder / "episode.json").exists() else {}
            if backend == "scripted" and status.get("status") in {"complete", "ended", "capped", "error", "refused"}:
                reference_attempts += 1
            target_issues = reference_issues if backend == "scripted" else issues
            if status.get("status") != "complete" or not (folder / "trajectory.json").exists():
                target_issues.append({"job": job["id"], "problem": status.get("status", "missing")})
                continue
            trace = read(folder / "trajectory.json")
            flags = [r for r in diagnostics(trace) if r["flags"]]
            if flags:
                receipts = sorted(trace["decisions"] + trace["other_actions"], key=lambda r: r["index"])
                rejected = {r["index"] for r in flags if "invalid_action" in r["flags"]}
                blocking = []
                for flag in flags:
                    recovered = flag["flags"] == ["invalid_action"] and any(
                        str(r["actor"]) == flag["actor"] and r["index"] > flag["index"]
                        and r["index"] not in rejected and r.get("action") != next(
                            x["action"] for x in receipts if x["index"] == flag["index"])
                        for r in receipts)
                    if backend == "llm" and recovered:
                        recovered_rejections.append({"job": job["id"], **flag})
                    else:
                        blocking.append(flag)
                if blocking:
                    target_issues.append({"job": job["id"], "problem": "mechanical_diagnostics", "flags": blocking})
            counts[cell] += 1
        games[name] = {"counts": counts, "issues": issues, "reference_issues": reference_issues,
                       "recovered_rejections": recovered_rejections,
                       "reference_attempts": reference_attempts,
                       "passed": reference_attempts >= 3 and counts["llm/control"] >= 3
                                 and counts["llm/treatment"] >= 3 and not issues}
    return {"passed": all(g["passed"] for g in games.values()), "games": games,
            "scope": "Gate the new LLM arms; known scripted failures remain reference diagnostics. "
                     "Isolated rejections followed by a different non-rejected action by the same seat "
                     "are reported separately; repeated failures, inactivity and unrecovered rejections block. "
                     "Intervention fidelity and human realism remain separate."}


def export_review(jobs, out, *, count=30, seed=926):
    """New immutable batch plus independent rating sheets; never alter old batches.

    Reviewers see seat-visible observations/actions, actual seat instructions, and
    outcomes, without private model reasoning or backend/arm labels. Objectives
    must remain visible so reviewers can assess behavior against those objectives. The private
    mapping pins original trace and job hashes for unblinding after both reviews.
    """
    if count < 1:
        raise ValueError("count must be positive")
    out = Path(out)
    if out.exists():
        raise ValueError("Review batch already exists; choose a new directory")
    candidates = []
    for job in jobs:
        folder = Path(job["folder"])
        if job.get("opponent_backend") != "llm" or job.get("opponent_arm") != "treatment":
            continue
        if not (folder / "episode.json").exists() or read(folder / "episode.json").get("status") != "complete":
            continue
        trace = read(folder / "trajectory.json")
        if not trace.get("complete"):
            continue
        candidates.append((job, trace))
    if len(candidates) < count:
        raise ValueError(f"Need {count} completed LLM treatment episodes; found {len(candidates)}")
    if len({j["id"] for j, _ in candidates}) != len(candidates):
        raise ValueError("Duplicate episode IDs")
    # Balanced selection across games before taking further examples of a game.
    rng = random.Random(seed)
    candidates.sort(key=lambda pair: pair[0]["id"])
    rng.shuffle(candidates)
    by_game = {}
    for pair in candidates:
        by_game.setdefault(pair[0]["game"], []).append(pair)
    chosen = []
    while len(chosen) < count:
        for game in sorted(by_game):
            if by_game[game] and len(chosen) < count:
                chosen.append(by_game[game].pop())
    rng.shuffle(chosen)
    examples, mapping = [], []
    for i, (job, trace) in enumerate(chosen):
        ident = f"example-{i + 1:03d}"
        receipts = sorted(trace["decisions"] + trace["other_actions"], key=lambda r: r["index"])
        instructions = {}
        opponent_path = Path(job["folder"]) / "opponent.json"
        if opponent_path.exists():
            for attempt in read(opponent_path).get("attempts", []):
                seat = str(attempt["player"])
                prompt = attempt["messages"][0]["content"]
                if seat in instructions and instructions[seat] != prompt:
                    raise ValueError("Opponent instructions changed within an episode")
                instructions[seat] = prompt
        examples.append({"id": ident, "game": job["game"], "focal_player": trace["actor"],
                         "complete": trace["complete"], "payoffs": trace.get("payoffs"),
                         "opponent_instructions": instructions,
                         "receipts": [{k: deepcopy(r.get(k)) for k in
                                       ("index", "actor", "observation", "action", "result", "error")}
                                      for r in receipts]})
        mapping.append({"id": ident, "job": deepcopy(job), "job_hash": digest(job), "trace_hash": digest(trace)})
    out.mkdir(parents=True, exist_ok=False)
    save(out / "examples.json", examples)
    save(out / "private-mapping.json", mapping)
    save(out / "manifest.json", {"version": "fig-opponent-review-2", "seed": seed, "count": count,
                                  "examples_hash": digest(examples), "mapping_hash": digest(mapping)})
    for reviewer in (1, 2):
        with (out / f"reviewer-{reviewer}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "rating", "evidence_indices", "notes"])
            writer.writerows((row["id"], "", "", "") for row in examples)
    (out / "README.md").write_text(
        "# Opponent realism review\n\nReview examples.json independently using your own reviewer CSV. "
        "Rate the nonfocal players: realistic, unrealistic, or insufficient. Cite receipt indices and "
        "describe failures of legal play, history responsiveness, participation, or persistent loops. "
        "Do not inspect private-mapping.json until both reviews are frozen. This batch is a new "
        "LLM cross-play diagnostic; existing scripted-policy annotations remain unchanged.\n")
    return {"out": str(out), "count": count, "examples_hash": digest(examples)}


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=Path, help="jobs.json from LLM and/or legacy runs")
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=926)
    args = parser.parse_args()
    jobs = [job for path in args.jobs for job in read(path)]
    if args.regression:
        result = regression_summary(jobs)
        save(args.out, result)
        return 0 if result["passed"] else 1
    export_review(jobs, args.out, count=args.count, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
