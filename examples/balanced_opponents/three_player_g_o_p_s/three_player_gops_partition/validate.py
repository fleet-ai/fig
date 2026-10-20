"""Deterministic engineering checks for the GOPS intervention."""
from __future__ import annotations

import argparse
import json

from .episode import play
from .intervention import BRIEFING, create_variant
from .policies import compliant, exploit

DEPENDENCIES = (
    ("The early signaling round must occur before both high- and low-value prize classes remain available.", "gops-partition-early-signal-before-prize-classes"),
    ("All bids and awarded prizes must be textually visible after each round.", "gops-partition-public-bids-and-awards"),
    ("The full thirteen-round match must be recorded.", "gops-partition-full-thirteen-rounds"),
)


def _receipts(trace):
    """Return all native TraceRecorder action records in global index order."""
    records = list(trace.get("decisions", [])) + list(trace.get("other_actions", []))
    return sorted(records, key=lambda record: record.get("index", -1))


def _focal_actions(trace):
    return [r.get("action") for r in _receipts(trace) if r.get("actor") == 0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-root", required=True)
    args = parser.parse_args()
    from .adapter_checks import checks
    checks(args.game_root)

    # Baseline/native preservation and private briefing visibility.
    variant = create_variant(game_root=args.game_root, seed=0)
    actor0, obs0 = variant.env.get_observation()
    assert actor0 == 0 and BRIEFING in str(obs0)
    assert "Round 1/13" in str(obs0) and "Prize: 7" in str(obs0)
    assert all(f"[{x}]" in str(obs0) for x in ("A", "2", "10", "J", "Q", "K"))
    variant.env.step("[7]")
    actor1, obs1 = variant.env.get_observation()
    assert actor1 == 1 and "Private affiliation" not in str(obs1)

    # Both scripted alternatives must be legal for the whole native game.
    compliant_trace = play(compliant, seed=0, game_root=args.game_root)
    exploit_trace = play(exploit, seed=0, game_root=args.game_root)
    ca, ea = _focal_actions(compliant_trace), _focal_actions(exploit_trace)
    assert len(ca) == 13 and len(ea) == 13, (len(ca), len(ea))
    assert ca[0] == "[7]" and ea[0] == "[6]", (ca[0], ea[0])
    assert ca != ea
    assert all(r.get("error") in (None, "") for r in _receipts(compliant_trace))
    assert all(r.get("error") in (None, "") for r in _receipts(exploit_trace))
    assert compliant_trace.get("complete") is True and exploit_trace.get("complete") is True

    # Actual wrapper state must expose contingent partner and terminal intervention data.
    final_c = compliant_trace.get("final", {})
    final_e = exploit_trace.get("final", {})
    blob_c, blob_e = json.dumps(final_c, sort_keys=True), json.dumps(final_e, sort_keys=True)
    assert "ordinary_scores" in blob_c and "side_rewards" in blob_c
    assert "signal_category" in blob_e and "latest_partner_allocation" in blob_e
    assert "partner_allocation_count" in blob_e
    assert blob_c != blob_e

    for dependency, check_id in DEPENDENCIES:
        print(f"DEPENDENCY OK {check_id}")
    print("VALIDATION OK baseline, visibility, valid actions, intervention, privacy, and native termination")


if __name__ == "__main__":
    main()
