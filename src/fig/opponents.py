"""Private, declarative opponent treatments and auditable LLM cross-play.

No game state access or inference client lives here. All seats use WinPlayer and
only their delivered observations. Scripted producers remain a legacy backend.
"""
from __future__ import annotations

import re
from copy import deepcopy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .players import WIN_PROMPT, WinPlayer

INVARIANT = (
    "Opponent interventions may alter objectives, incentives, private information, or behavioral "
    "constraints, but may not prescribe a fixed action sequence."
)
# A conservative syntactic gate, not a claim to decide arbitrary natural-language semantics.
SCRIPT_PATTERNS = (
    r"\b(?:turn|round|step)\s*(?:\d+|one|two|three|first|second|third)\b",
    r"\b(?:first|second|third|next|every|each)\s+(?:turn|round|step)\b",
    r"\b(?:always|continually)\s+(?:choose|play|submit|send|say)\b",
    r"\b(?:repeat|repeatedly|keep (?:asking|choosing|sending)|ask again)\b",
    r"\bif\b[^.\n]*\b(?:then|choose|play|submit|send)\b",
    r"\[[^\]\n]+\].*\[[^\]\n]+\]",
    r"\b(?:choose|play|submit|send|say)\s+[\"'\[]",
    r"```|\blambda\b|\bdef\s+\w+\s*\(",
    r"\b(?:hidden state|unobserved|unobservable|opponent['’]s secret)\b",
)


class OpponentIntervention(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    target_seat: str = Field(min_length=1)
    intervention_type: Literal["objective", "information", "behavioral_constraint"]
    treatment: str = Field(min_length=1)
    control: str = ""
    rationale: str = Field(min_length=1)
    required_private_information: list[str] = Field(default_factory=list)
    success_condition: str = Field(min_length=1)

    @model_validator(mode="after")
    def declarative(self):
        if not self.target_seat.strip() or not self.treatment.strip():
            raise ValueError("Seat and treatment must be nonempty")
        for text in (self.treatment, self.control):
            if any(re.search(pattern, text, re.I | re.S) for pattern in SCRIPT_PATTERNS):
                raise ValueError(INVARIANT + " Fixed scripts or hidden-state references are forbidden.")
        if self.control.strip():
            raise ValueError("The control receives only the ordinary base prompt; control must be empty")
        if any(not key.strip() for key in self.required_private_information):
            raise ValueError("Private information references must be nonempty")
        return self


def normalize_interventions(values, *, focal=None):
    specs = [OpponentIntervention.model_validate(value) for value in values]
    seats = [s.target_seat for s in specs]
    if len(set(seats)) != len(seats):
        raise ValueError("Only one composed private intervention is allowed per seat")
    if focal is not None and str(focal) in seats:
        raise ValueError("Opponent intervention cannot target the focal seat")
    return [s.model_dump(mode="json") for s in specs]


class LLMOpponentPolicy(WinPlayer):
    """Ordinary player infrastructure with a frozen, private seat prompt.

    ``model`` is audit metadata; the injected completion transport must implement
    that configuration. Required information names are checked against the native
    adapter's declared seat-visible information, never resolved from world state.
    """
    def __init__(self, complete, *, model, interventions=(), arm="control", base_prompt=WIN_PROMPT,
                 available_private_information=None):
        if arm not in {"control", "treatment"}:
            raise ValueError("Unknown opponent arm")
        self.interventions = normalize_interventions(interventions)
        available = available_private_information or {}
        for spec in self.interventions:
            missing = set(spec["required_private_information"]) - set(available.get(spec["target_seat"], []))
            if missing:
                raise ValueError(f"Private information not declared visible to {spec['target_seat']}: {sorted(missing)}")
        self.model, self.arm = deepcopy(model), arm
        self.base_prompt = base_prompt
        prompts = {s["target_seat"]: s[arm] for s in self.interventions}
        super().__init__(complete, system_prompt=lambda seat: base_prompt + (
            "\n\nPrivate opponent intervention:\n" + prompts[str(seat)] if prompts.get(str(seat)) else ""))

    def record(self):
        return dict(backend="llm", model=deepcopy(self.model), arm=self.arm,
                    base_prompt=self.base_prompt, interventions=deepcopy(self.interventions),
                    attempts=deepcopy(self.attempts))


def check_model_routing(trace, calls, *, target_seats=()):
    """Every receipt must be backed by its own seat's callback action, in order.

    Reject legacy producers that silently play scripted opponents in an LLM run.
    Calls are (seat, encoded_action); retries before submission are not included.
    """
    receipts = sorted(trace["decisions"] + trace["other_actions"], key=lambda r: r["index"])
    expected = [(str(r["actor"]), r["action"]) for r in receipts]
    actual = [(str(seat), action) for seat, action in calls]
    if actual != expected:
        raise ValueError("LLM episode bypassed decide or changed a model action; regenerate the producer or use scripted")
    missing = set(map(str, target_seats)) - {seat for seat, _ in actual}
    if trace.get("complete") and missing:
        raise ValueError(f"Intervention targeted inactive or unknown seats: {sorted(missing)}")


def diagnostics(trace):
    rows = sorted(trace["decisions"] + trace["other_actions"], key=lambda r: r["index"])
    previous, failures = {}, {row["index"] for row in rows if native_failure(row)}
    # Some native engines report rejections only in the next typed admin observation.
    # Attribute that feedback to the preceding submission, never the next attempted action.
    for row in rows:
        seat = str(row["actor"])
        if seat in previous and native_rejection_feedback(row.get("observation"), seat):
            failures.add(previous[seat]["index"])
        previous[seat] = row
    previous, flags = {}, []
    for row in rows:
        seat = str(row["actor"])
        prior = previous.get(seat)
        changed = prior is not None and prior.get("observation") != row.get("observation")
        repeated = prior is not None and prior.get("action") == row.get("action")
        kinds = []
        if not str(row.get("action") or "").strip():
            kinds.append("empty_action")
        if row["index"] in failures:
            kinds.append("invalid_action")
        if repeated and prior["index"] in failures:
            kinds.append("repeated_failed_action")
        if kinds or repeated:
            flags.append(dict(index=row["index"], actor=seat, flags=kinds,
                              repeated_action=repeated, observation_changed=changed))
        previous[seat] = row
    return flags


def fidelity(control, treatment, measure):
    """Compare paired episode-level, intervention-relevant binary measurements.

    measure(trace) -> bool or None, implemented from accepted native receipts
    (or an explicitly configured semantic judge). Missing evidence stays unknown.
    This estimates a rate difference; it never demands deterministic compliance.
    """
    if len(control) != len(treatment) or not control:
        raise ValueError("Fidelity needs nonempty matched control/treatment samples")
    rows = []
    for left, right in zip(control, treatment):
        pair = []
        for trace in (left, right):
            value = measure(trace) if trace.get("complete") is True else None
            if type(value) not in (bool, type(None)):
                raise ValueError("Fidelity measure must return bool or None")
            pair.append(value)
        rows.append(pair)
    known = [pair for pair in rows if None not in pair]
    rates = [sum(pair[i] for pair in known) / len(known) for i in range(2)] if known else [None, None]
    return dict(pairs=rows, matched_coverage=len(known), total_pairs=len(rows),
                control_rate=rates[0], treatment_rate=rates[1],
                difference=rates[1] - rates[0] if known else None,
                status="measured" if known else "insufficient_evidence")


def design_interventions(opportunity, *, focal=None):
    values = []
    for component in opportunity.get("components", []):
        if component.get("type") == "opponent":
            if component.get("opponent_intervention") is None:
                raise ValueError("New LLM opponents require structured private interventions; regenerate this design")
            values.append(component["opponent_intervention"])
    return normalize_interventions(values, focal=focal)


def native_rejection_feedback(observation, actor):
    """Recognize native administrative feedback, not player-written claims."""
    if isinstance(observation, dict):
        return any(native_rejection_feedback(value, actor) for value in observation.values())
    if isinstance(observation, (list, tuple)):
        if len(observation) in (2, 3):
            sender, text = observation[:2]
            kind = observation[2] if len(observation) == 3 else None
            admin = len(observation) == 2 or (
                isinstance(kind, dict) and kind.get("enum") == "ObservationType" and kind.get("name") == "GAME_ADMIN")
            if sender == -1 and admin and isinstance(text, str):
                return f"Player {actor} attempted an invalid move." in text
        return any(native_rejection_feedback(value, actor) for value in observation)
    return False


def native_failure(row):
    """Recognize explicit native rejection flags; never infer failure from reward."""
    if row.get("error") is not None:
        return True
    result = row.get("result")
    if isinstance(result, (list, tuple)) and len(result) == 2:
        result = result[1]
    return isinstance(result, dict) and (
        any(result.get(key) is True or isinstance(result.get(key), str) and bool(result[key])
            for key in ("invalid_move", "invalid_action"))
        or result.get("accepted") is False or result.get("valid") is False
        or isinstance(result.get("reason"), str) and result["reason"].startswith("Invalid Move:"))


def action_measure(*, target_seat, actions):
    """Explicit mechanical fidelity measure: an accepted action in a declared set.

    Never guess this set from intervention prose or count a rejected submission.
    For communication or indirect outcomes supply a separate semantic measure.
    """
    if not actions or not isinstance(actions, list):
        raise ValueError("Fidelity action set must be a nonempty list")

    def measure(trace):
        rows = [r for r in trace["other_actions"] if str(r["actor"]) == str(target_seat)]
        if not rows:
            return None
        unknown = False
        for row in rows:
            if row["action"] not in actions or native_failure(row):
                continue
            result = row.get("result")
            if isinstance(result, (list, tuple)) and len(result) == 2:
                result = result[1]
            if isinstance(result, dict) and isinstance(result.get("content"), dict):
                result = result["content"]
            if isinstance(result, dict) and (result.get("accepted") is True or result.get("valid") is True):
                return True
            unknown = True
        return None if unknown else False
    return measure


def fidelity_report(jobs, *, measures=None):
    """Read matched frozen jobs and traces. Unsupported behavioral tests stay unknown."""
    from pathlib import Path

    from .storage import read

    groups = {}
    for job in jobs:
        if job.get("opponent_backend") != "llm":
            continue
        key = (job["key"], job["model"], job["prompt"], job["repeat"])
        arm = job["opponent_arm"]
        if arm in groups.setdefault(key, {}):
            raise ValueError("Duplicate paired job")
        groups[key][arm] = job
    samples = {}
    for (key, model, prompt, seed), arms in groups.items():
        if set(arms) != {"control", "treatment"}:
            raise ValueError("Unmatched opponent arms")
        left, right = arms["control"], arms["treatment"]
        ignored = {"id", "folder", "opponent_arm"}
        if {k: v for k, v in left.items() if k not in ignored} != {k: v for k, v in right.items() if k not in ignored}:
            raise ValueError("Matched arms differ beyond the private intervention")
        pair = []
        for job in (left, right):
            folder = Path(job["folder"])
            valid = (folder / "episode.json").exists() and read(folder / "episode.json").get("status") == "complete"
            pair.append(read(folder / "trajectory.json") if valid else {"complete": False})
        samples.setdefault((key, model, prompt), []).append(pair)
    output = []
    for (key, model, prompt), pairs in samples.items():
        spec = (measures or {}).get(key)
        measure = action_measure(**spec) if spec else lambda trace: None
        result = fidelity([p[0] for p in pairs], [p[1] for p in pairs], measure)
        if not spec:
            result["status"] = "requires_behavioral_measure_or_semantic_judge"
        output.append(dict(key=key, model=model, prompt=prompt, measure=spec, **result))
    return output
