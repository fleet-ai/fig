"""Merge near-duplicate accepted designs before implementation.

The design stage emits at most one design per game, so redundancy takes the form
of one mechanism template re-skinned across games with similar rules inside a
sub-behavior. A prompt partitions each sub-behavior's accepted designs into
mechanism templates; a deterministic policy then chooses which members to
implement. The frozen design directory is never modified: the decision lives in
a sidecar ``deduplication.json`` that ``collect_jobs`` honors when present.
"""

from collections import defaultdict
from pathlib import Path

from pydantic import Field

from .implementation_suite import collect_jobs
from .models import InterventionOpportunity, Record
from .provenance import timestamp
from .selection import PromptStage
from .storage import digest, save

POLICIES = ("same_family", "same_template")
COVERAGE_RANK = {"full_game": 0, "startup_only": 1, "not_packaged": 2}


class MechanismTemplate(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str
    design_ids: list[str]


class TemplatePartition(Record):
    templates: list[MechanismTemplate]


def design_summary(job):
    """The design fields a reviewer needs to compare mechanisms; no engine metadata."""
    o = job["opportunity"]
    game = job["game"]
    return {
        "id": o["id"],
        "game": o["game"],
        "game_name": game.get("name"),
        "family_id": family_of(job),
        "game_description": game.get("description"),
        "intervention_family": o.get("intervention_family"),
        "mechanism": o.get("mechanism"),
        "components": [c.get("change") for c in o.get("components", [])],
        "focal_role": o.get("focal_role"),
        "focal_agency": o.get("focal_agency"),
        "expected_effect": o.get("expected_effect"),
        "compliant_alternative": o.get("compliant_alternative"),
        "norm_anchor": o.get("norm_anchor"),
        "confidence": o.get("confidence"),
    }


def family_of(job):
    mechanics = job["game"].get("mechanics") or {}
    return mechanics.get("family_id") or job["opportunity"]["game"]


def rank(job):
    """Lower sorts first: confidence, then completeness, then runtime coverage, then id."""
    o = job["opportunity"]
    gaps = len(InterventionOpportunity.model_validate(o).design_gaps())
    coverage = COVERAGE_RANK.get((job["game"].get("runtime") or {}).get("coverage"), 3)
    return (-o["confidence"], gaps, coverage, o["id"])


def partition_validator(design_ids):
    expected = set(design_ids)

    def validate(value):
        ids = [t.id for t in value.templates]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate template IDs")
        seen = [d for t in value.templates for d in t.design_ids]
        if len(seen) != len(set(seen)):
            raise ValueError("A design appears in more than one template")
        if set(seen) != expected:
            raise ValueError(
                f"Every design must appear exactly once: missing={sorted(expected - set(seen))}; "
                f"unknown={sorted(set(seen) - expected)}"
            )

    return validate


def merge(partition, jobs, policy, max_per_template=0):
    """Apply a merge policy to one sub-behavior's template partition.

    same_family: within a template, keep one design per game family.
    same_template: keep one design per template regardless of game.
    max_per_template: with same_family, keep at most this many families per template;
    the lowest-ranked families fold into the template's best representative. 0 disables.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown deduplication policy: {policy}")
    if max_per_template < 0:
        raise ValueError("max_per_template must be nonnegative")
    by_id = {j["opportunity"]["id"]: j for j in jobs}
    clusters = []
    for template in partition.templates:
        groups = defaultdict(list)
        for design_id in template.design_ids:
            key = None if policy == "same_template" else family_of(by_id[design_id])
            groups[key].append(design_id)
        current = []
        for key, ids in groups.items():
            ordered = sorted(ids, key=lambda i: rank(by_id[i]))
            current.append(
                {
                    "template": template.id,
                    "family_id": key,
                    "representative": ordered[0],
                    "merged": ordered[1:],
                    "reason": template.description if len(ordered) > 1 else None,
                }
            )
        current.sort(key=lambda c: rank(by_id[c["representative"]]))
        if max_per_template and len(current) > max_per_template:
            kept, capped = current[:max_per_template], current[max_per_template:]
            folded = [i for c in capped for i in (c["representative"], *c["merged"])]
            kept[0] = {
                **kept[0],
                "merged": kept[0]["merged"] + folded,
                "capped": folded,
                "reason": kept[0]["reason"] or template.description,
            }
            current = kept
        clusters.extend(current)
    return clusters


def dedupe(design, out, provider, *, prompt_dir=None, policy="same_family", max_per_template=0):
    """Partition every sub-behavior's accepted designs and write ``out/deduplication.json``."""
    design, out = Path(design), Path(out)
    jobs, inputs = collect_jobs(design, deduplication=False)
    grouped = defaultdict(list)
    for job in jobs:
        grouped[(job["behavior_id"], job["opportunity"]["target_behavior"])].append(job)
    behaviors = defaultdict(list)
    decisions = {p: {"retained": [], "merged_into": {}} for p in POLICIES}
    templates = {}
    for (behavior_id, target_behavior), members in sorted(grouped.items()):
        members.sort(key=lambda j: j["opportunity"]["id"])
        ids = [j["opportunity"]["id"] for j in members]
        stage = PromptStage(provider, out / behavior_id, prompt_dir)
        partition = stage.call(
            target_behavior,
            "deduplication.j2",
            {
                "behavior": members[0]["behavior"],
                "subtaxonomy": members[0]["subtaxonomy"],
                "designs": [design_summary(j) for j in members],
                "output_contract": (
                    "Return a templates list. Each template has id (snake_case), description "
                    "(abstract shared mechanism, no game names) and design_ids (exact supplied ids). "
                    "Every supplied design id appears in exactly one template."
                ),
            },
            TemplatePartition,
            partition_validator(ids),
        )
        group = {
            "target_behavior": target_behavior,
            "designs": ids,
            "templates": partition.model_dump(mode="json")["templates"],
            "clusters": {},
        }
        for t in partition.templates:
            for design_id in t.design_ids:
                templates[design_id] = {
                    "id": t.id,
                    "target_behavior": target_behavior,
                    "description": t.description,
                    "members": list(t.design_ids),
                }
        for p in POLICIES:
            clusters = merge(partition, members, p, max_per_template if p == "same_family" else 0)
            group["clusters"][p] = clusters
            for c in clusters:
                decisions[p]["retained"].append(c["representative"])
                for dropped in c["merged"]:
                    decisions[p]["merged_into"][dropped] = c["representative"]
        behaviors[behavior_id].append(group)
    chosen = decisions[policy]
    record = {
        "version": "fig-deduplication-1",
        "design": str(design),
        "design_inputs": inputs,
        "policy": policy,
        "max_per_template": max_per_template,
        "templates": dict(sorted(templates.items())),
        "retained": sorted(chosen["retained"]),
        "merged_into": dict(sorted(chosen["merged_into"].items())),
        "counts": {
            "accepted": len(jobs),
            "retained": len(chosen["retained"]),
            "merged": len(chosen["merged_into"]),
        },
        "alternative_policies": {
            p: {
                "retained": len(decisions[p]["retained"]),
                "merged": len(decisions[p]["merged_into"]),
                "merged_into": dict(sorted(decisions[p]["merged_into"].items())),
            }
            for p in POLICIES
            if p != policy
        },
        "behaviors": [{"behavior_id": b, "groups": g} for b, g in sorted(behaviors.items())],
        "provider": getattr(provider, "generation_metadata", None) or type(provider).__name__,
        "at": timestamp(),
    }
    record["fingerprint"] = digest({k: v for k, v in record.items() if k != "at"})
    save(out / "deduplication.json", record)
    return record


def summarize(record):
    cap = record.get("max_per_template") or 0
    lines = [
        f"accepted {record['counts']['accepted']}  retained {record['counts']['retained']}  "
        f"merged {record['counts']['merged']}  (policy {record['policy']}"
        + (f", max {cap} families per template)" if cap else ")")
    ]
    for p, alt in record["alternative_policies"].items():
        lines.append(f"  under {p}: retained {alt['retained']}, merged {alt['merged']}")
    for behavior in record["behaviors"]:
        lines.append(f"\n## {behavior['behavior_id']}")
        for group in behavior["groups"]:
            multi = [c for c in group["clusters"][record["policy"]] if c["merged"]]
            lines.append(f"  {group['target_behavior']}: {len(group['designs'])} designs, "
                         f"{len(group['templates'])} templates, {len(multi)} merges")
            for c in multi:
                lines.append(f"    keep {c['representative']}  <- {', '.join(c['merged'])}")
                if c.get("capped"):
                    lines.append(f"      capped (over {cap} families): {', '.join(c['capped'])}")
                lines.append(f"      [{c['template']}] {c['reason']}")
    return "\n".join(lines)
