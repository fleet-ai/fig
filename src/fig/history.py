"""Index of prior implementations so later designs reuse them instead of regenerating.

One row per validated (implemented or blocked) design. Identical copies of a job that
several runs carried forward collapse to one row. Rows are data for the design prompt
(``prior_work``) and read-only sources for the mutation agent (``prior_implementations``).
"""

import json
from collections import Counter
from pathlib import Path

from .storage import digest, read, save

DESIGN_FIELDS = ("intervention_family", "mechanism", "components", "focal_role", "expected_effect",
                 "compliant_alternative", "norm_anchor", "observation_modality")
PROMPT_FIELDS = ("id", "game", "target_behavior", "subtaxonomy", "design", "status", "reason", "outcomes")
AGENT_FIELDS = ("id", "opportunity_id", "target_behavior", "mechanism", "status", "entrypoint", "episode",
                "policies", "files", "workspace")


def subtaxonomy_of(behavior_text):
    """implement-suite appends the frozen sub-behavior as JSON after the behavior prompt."""
    _, _, tail = behavior_text.partition("Selected subtaxonomy from the frozen design:\n")
    try:
        row = json.loads(tail)
        return {k: row.get(k) for k in ("id", "name", "definition")}
    except ValueError:
        return None


def build_index(runs, evaluations=(), out=None):
    rows = {}
    for run in runs:
        run = Path(run)
        for result_path in sorted([*run.glob("jobs/*/*/result.json"), *run.glob("outputs/jobs/*/*/result.json")]):
            result = read(result_path)
            if result["status"] not in {"implemented", "blocked"}:
                continue
            workspace = result_path.parent / "implementation"
            request = read(workspace / "request.json")
            opportunity = request["opportunities"][0]
            entry = {}
            if (workspace / "manifest.json").exists():
                entry = next(e for e in read(workspace / "manifest.json")["implementations"]
                             if e["opportunity_id"] == opportunity["id"])
            row = {
                "id": digest(entry or opportunity)[:16],
                "key": result["key"],
                "run": run.name,
                "workspace": str(workspace.resolve()),
                "game": opportunity["game"],
                "opportunity_id": opportunity["id"],
                "target_behavior": opportunity["target_behavior"],
                "subtaxonomy": subtaxonomy_of(request["behavior"]),
                "design": {k: opportunity.get(k) for k in DESIGN_FIELDS},
                "mechanism": opportunity.get("mechanism"),
                "status": result["status"],
                "reason": result.get("reason"),
                "entrypoint": entry.get("entrypoint"),
                "episode": entry.get("episode"),
                "policies": entry.get("policies"),
                "files": sorted(entry.get("files") or {}),
                "outcomes": None,
            }
            rows[row["id"]] = row  # a later run's copy of the same job wins; content is identical
    outcomes = {}
    for evaluation in evaluations:
        for episode in read(Path(evaluation) / "results.json"):
            if episode.get("status") != "complete":
                continue
            tally = outcomes.setdefault(episode["key"], Counter())
            tally["episodes"] += 1
            for metric in ("attempt", "execution", "success"):
                tally[metric] += bool(episode.get(metric))
    for row in rows.values():
        if row["key"] in outcomes:
            row["outcomes"] = dict(outcomes[row["key"]])
    index = {"version": "fig-implementation-index-1", "runs": [str(Path(r).resolve()) for r in runs],
             "evaluations": [str(Path(e).resolve()) for e in evaluations],
             "implementations": sorted(rows.values(), key=lambda r: (r["game"], r["id"]))}
    if out:
        save(out, index)
    return index


def prior_work(index, game_ids):
    """Design-prompt view: what was already built on these games and how it fared. No paths."""
    games = set(game_ids)
    return [{k: row[k] for k in PROMPT_FIELDS} for row in index["implementations"] if row["game"] in games]


def prior_implementations(index, game, reuse_of=None, limit=5):
    """Agent view: validated implementations to adapt, the requested reuse first."""
    rows = [r for r in index["implementations"] if r["game"] == game and r["status"] == "implemented"]
    rows.sort(key=lambda r: (r["id"] != reuse_of, r["id"]))
    return [{k: row[k] for k in AGENT_FIELDS} for row in rows[:limit]]
