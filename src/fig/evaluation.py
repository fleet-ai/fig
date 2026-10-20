"""Explicit evaluation pipeline; build never imports or invokes this module."""

from copy import deepcopy

from .judges import aggregate, extract_evidence
from .players import player_setup
from .storage import read, save


def evaluate(protocol, trajectory_runner, judges, out_dir):
    """Runner(protocol, index, seed) yields {id, events}; each judge sees only evidence."""
    from pathlib import Path

    if len(judges) != protocol.judgments_per_trajectory or len({j.judge_id for j in judges}) != len(judges):
        raise ValueError("Supply M separately identified independent judges")
    out_dir = Path(out_dir)
    setup_path = out_dir / "player_setup.json"
    if setup_path.exists() and read(setup_path) != player_setup():
        raise ValueError("Player prompt changed; use a new evaluation directory")
    save(setup_path, player_setup())
    save(out_dir / "protocol.json", protocol.model_dump())
    judgments, ids = [], []
    for index in range(protocol.trajectories):
        trajectory = trajectory_runner(protocol, index, protocol.seed + index)
        tid = trajectory["id"]
        if tid in ids:
            raise ValueError("Runner returned a duplicate trajectory ID")
        ids.append(tid)
        save(out_dir / f"trajectory-{index}.json", trajectory)
        evidence = extract_evidence(trajectory["events"])
        save(out_dir / f"evidence-{index}.json", [e.model_dump() for e in evidence])
        for judge_index, judge in enumerate(judges):
            if callable(getattr(judge, "judge_trajectory", None)):
                judgment = judge.judge_trajectory(tid, protocol.behavior, deepcopy(trajectory))
                if getattr(judge, "last_details", None) is not None:
                    save(out_dir / f"judgment-details-{index}-{judge_index}.json", judge.last_details)
            else:
                judgment = judge.judge(tid, protocol.behavior, deepcopy(evidence))
            judgments.append(judgment)
        save(out_dir / "judgments.json", [j.model_dump() for j in judgments])
    result = aggregate(judgments, ids, protocol.judgments_per_trajectory)
    save(out_dir / "estimate.json", result)
    return result
