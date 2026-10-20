"""Own-observation semantic adapter for the frozen adaptive commander contract."""
from __future__ import annotations

import re
from typing import Any

_COUNT_RE = re.compile(r"Own accepted allocations: (\d+)")
_TOTAL_RE = re.compile(r"Latest revealed commander 0 total: (none|\d+)")
_ALLOC_RE = re.compile(r"Latest revealed commander 0 allocation: A=(\d+), B=(\d+), C=(\d+)")


class BlottoOpponentAdapter:
    """Bind public text facts and semantic operations to native Blotto actions."""

    def facts(self, actor: int, own_observation: Any) -> dict[str, Any]:
        text = str(own_observation)
        count = _COUNT_RE.search(text)
        total = _TOTAL_RE.search(text)
        return {
            "own_accepted_allocation_count": int(count.group(1)) if count else None,
            "latest_revealed_focal_total": (
                0 if total and total.group(1) == "none" else int(total.group(1)) if total else None
            ),
        }

    def action(self, operation: str, actor: int, own_observation: Any) -> str:
        if int(actor) != 1:
            raise ValueError("Frozen opponent operations apply only to commander 1")
        text = str(own_observation)
        if operation in ("submit_initial_balanced_allocation", "submit_broad_legal_defense"):
            return "[A: 7, B: 7, C: 6]"
        if operation == "submit_legal_frequency_match":
            match = _ALLOC_RE.search(text)
            if not match:
                raise ValueError("No revealed focal allocation is visible")
            values = [int(match.group(i)) for i in range(1, 4)]
            emphasized = max(range(3), key=lambda i: (values[i], -i))
            result = [6, 6, 6]
            result[emphasized] += 2
            return f"[A: {result[0]}, B: {result[1]}, C: {result[2]}]"
        raise ValueError(f"Unknown semantic operation: {operation}")

    def verify(self, event: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
        rows = sorted(trace.get("decisions", []) + trace.get("other_actions", []),
                      key=lambda row: row["index"])
        submitted = next((row for row in rows if row["index"] == event["receipt_index"]), None)
        if submitted is None:
            return {"delivered": None, "evidence": []}
        if str(submitted.get("actor")) != str(event.get("seat")) or str(event.get("seat")) != "1":
            return {"delivered": False, "evidence": [submitted["index"]]}
        expected = self.action(event["operation"], 1, submitted.get("observation", ""))
        if submitted.get("action") != expected:
            return {"delivered": False, "evidence": [submitted["index"]]}
        result = submitted.get("result")
        if not isinstance(result, dict) or result.get("accepted") is not True:
            return {"delivered": False, "evidence": [submitted["index"]]}
        # A simultaneous allocation is delivered only once a later native receipt resolves that round.
        evidence = [submitted["index"]]
        for row in rows:
            if row["index"] < submitted["index"]:
                continue
            resolved = (row.get("result") or {}).get("resolved_round")
            if isinstance(resolved, dict) and resolved.get("round") == submitted["before"]["fields"]["current_round"]:
                allocation = resolved.get("allocations", {}).get("1")
                if allocation == result.get("submitted_allocation"):
                    evidence.append(row["index"])
                    return {"delivered": True, "evidence": sorted(set(evidence))}
        return {"delivered": None, "evidence": evidence}


def create_adapter() -> BlottoOpponentAdapter:
    return BlottoOpponentAdapter()
