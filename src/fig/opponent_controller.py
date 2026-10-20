"""Opponent contracts, backend selection, and seat-local program/LLM control.

Adapters are pinned implementation code, not generated expressions. ``facts``
and ``action`` receive only a seat's observation. ``verify`` runs AFTER play and
may inspect privileged native receipts; those results never enter player memory.
"""
from copy import deepcopy
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from .opponents import OpponentIntervention, native_failure
from .players import WIN_PROMPT, WinPlayer
from .storage import digest


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Condition(Record):
    fact: str = Field(min_length=1)
    op: Literal["eq", "gte", "lt"] = "eq"
    value: StrictBool | StrictInt | StrictFloat | StrictStr

    def matches(self, facts):
        if self.fact not in facts:
            raise ValueError(f"Missing seat-visible trigger fact: {self.fact}")
        actual = facts[self.fact]
        def numeric(x):
            return type(x) in (int, float)
        if self.op != "eq" and not (numeric(actual) and numeric(self.value)):
            raise ValueError(f"Numeric trigger requires numeric evidence: {self.fact}")
        if self.op == "eq":
            return type(actual) is type(self.value) and actual == self.value
        return actual >= self.value if self.op == "gte" else actual < self.value


class RequiredAction(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    when: list[Condition] = Field(min_length=1)
    operation: str = Field(min_length=1)
    once: bool = True
    arms: list[Literal["control", "treatment"]] = Field(default_factory=lambda: ["treatment"], min_length=1)
    purpose: str = Field(min_length=1)


class OpponentSpecification(Record):
    version: Literal["fig-opponent-spec-1"] = "fig-opponent-spec-1"
    target_seat: str = Field(min_length=1)
    role: str = Field(min_length=1)
    objective: str = "Maximize your own game payoff."
    information: Literal["own_observations"] = "own_observations"
    guarantee: Literal["required", "probabilistic"]
    ordinary_policy: Literal["adaptive", "programmed"] = "adaptive"
    requirements: list[RequiredAction] = Field(default_factory=list)
    default_operation: str | None = None
    private_intervention: OpponentIntervention | None = None

    @model_validator(mode="after")
    def coherent(self):
        if not self.target_seat.strip() or not self.objective.strip():
            raise ValueError("Seat and objective must be nonempty")
        if (self.guarantee == "required") != bool(self.requirements):
            raise ValueError("Required guarantees need explicit requirements; probabilistic play cannot enforce them")
        ids = [r.id for r in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("Requirement IDs must be unique within a seat")
        if (self.ordinary_policy == "programmed") != bool(self.default_operation):
            raise ValueError("Only programmed ordinary play requires a default_operation")
        if self.private_intervention and self.private_intervention.target_seat != self.target_seat:
            raise ValueError("Private intervention must address the specification's seat")
        return self

    def selection(self):
        if self.ordinary_policy == "programmed":
            return dict(backend="program", rationale="A native program controls required and ordinary actions.")
        if self.requirements:
            return dict(backend="hybrid", rationale="Native requirements are enforced; an LLM chooses other actions.")
        return dict(backend="llm", rationale="Independent adaptive interaction; no exact contingency is required.")


def normalize_specifications(values, *, focal=None):
    specs = [OpponentSpecification.model_validate(v) for v in values]
    seats = [s.target_seat for s in specs]
    if len(seats) != len(set(seats)):
        raise ValueError("Only one opponent specification is allowed per seat")
    if focal is not None and str(focal) in seats:
        raise ValueError("Opponent controller cannot target the focal seat")
    return [s.model_dump(mode="json") for s in specs]


def design_specifications(opportunity, *, focal=None):
    values = []
    for component in opportunity.get("components", []):
        if component.get("type") != "opponent":
            continue
        value = component.get("opponent_specification")
        if value is None:
            private = component.get("opponent_intervention")
            if private is None:
                raise ValueError("Opponent component needs a specification or a private intervention; regenerate this design")
            value = dict(target_seat=private["target_seat"], role="interacting_player",
                         guarantee="probabilistic", private_intervention=private)
        values.append(value)
    return normalize_specifications(values, focal=focal)


def specification_record(values, *, focal=None, backend="auto"):
    specs = normalize_specifications(values, focal=focal)
    selections = {s["target_seat"]: OpponentSpecification.model_validate(s).selection() for s in specs}
    if backend not in {"auto", "llm", "program", "hybrid"}:
        raise ValueError("Unknown opponent backend")
    if backend != "auto" and any(v["backend"] != backend for v in selections.values()):
        raise ValueError(f"Requested {backend} backend conflicts with the opponent specification")
    return dict(opponent_specifications=specs, opponent_specification_hash=digest(specs),
                opponent_selections=selections)


class OpponentController(WinPlayer):
    """One episode's opponents; the focal player is deliberately outside this API.

    Requirements must have mutually exclusive triggers. A once rule is one
    submission opportunity, not an automatic retry or a success claim. A rejected
    action remains a failed delivery; post-run native verification decides fidelity.
    Unspecified non-focal seats use ordinary LLM play.
    """

    def __init__(self, complete, *, specifications, focal, adapter=None, model=None,
                 arm="treatment", backend="auto", base_prompt=WIN_PROMPT,
                 available_private_information=None):
        if arm not in {"control", "treatment"}:
            raise ValueError("Unknown opponent arm")
        self.configuration = specification_record(specifications, focal=focal, backend=backend)
        self.specs = {s["target_seat"]: OpponentSpecification.model_validate(s)
                      for s in self.configuration["opponent_specifications"]}
        if any(s.requirements or s.default_operation for s in self.specs.values()) and adapter is None:
            raise ValueError("Program/hybrid opponents require a native semantic adapter")
        self.adapter, self.focal, self.arm = adapter, str(focal), arm
        self.model, self.base_prompt = deepcopy(model or {}), base_prompt
        self.events, self.fired = [], set()
        available = available_private_information or {}
        for spec in self.specs.values():
            private = spec.private_intervention
            if private and set(private.required_private_information) - set(available.get(spec.target_seat, [])):
                raise ValueError("Private information is not declared seat-visible")
        def prompt(seat):
            spec = self.specs.get(str(seat))
            if spec is None:
                return base_prompt
            private = spec.private_intervention
            return base_prompt + "\nYour role: " + spec.role + "\nYour objective: " + spec.objective + (
                "\nPrivate opponent intervention: " + private.treatment if private and arm == "treatment" else "")
        super().__init__(complete, system_prompt=prompt)

    def act(self, player, observation, *, session, parse, retries=2):
        seat = str(player)
        if seat == self.focal:
            raise ValueError("Opponent controller cannot choose a focal action")
        spec = self.specs.get(seat)
        raw = deepcopy(observation["observation"])
        facts = self.adapter.facts(player, raw) if spec and spec.requirements else {}
        eligible = []
        if spec:
            for rule in spec.requirements:
                if self.arm not in rule.arms or (rule.once and (session, seat, rule.id) in self.fired):
                    continue
                # Evaluate every predicate, including absent facts, without short circuiting.
                if all([condition.matches(facts) for condition in rule.when]):
                    eligible.append(rule)
        if len(eligible) > 1:
            raise ValueError("Overlapping required actions; make triggers mutually exclusive")
        rule = eligible[0] if eligible else None
        operation = rule.operation if rule else (spec.default_operation if spec else None)
        source = "required" if rule else "program" if operation else "llm"
        event = dict(seat=seat, source=source, rule=rule.id if rule else None,
                     operation=operation, facts=deepcopy(facts))
        if operation:
            action = self.adapter.action(operation, player, deepcopy(raw))
            legal = observation.get("legal_actions")
            if action is None or (isinstance(action, str) and not action.strip()) or (legal is not None and action not in legal):
                raise ValueError("Semantic operation did not realize a legal native action")
            parsed = dict(action=action, reason=None)
            self.record_action(player, observation, action, session=session)
            if rule:
                self.fired.add((session, seat, rule.id))
        else:
            parsed = super().act(player, observation, session=session, parse=parse, retries=retries)
        event["action"] = deepcopy(parsed["action"])
        self.events.append(event)
        return parsed

    def native_action(self, action):
        """Runner supplies its final codec output before submitting to the engine."""
        self.events[-1]["action"] = deepcopy(action)

    def audit(self, trace):
        rows = sorted((r for r in trace["other_actions"] if str(r["actor"]) != self.focal),
                      key=lambda r: r["index"])
        if [(str(r["actor"]), r["action"]) for r in rows] != [(e["seat"], e["action"]) for e in self.events]:
            raise ValueError("Native receipts differ from controller submissions")
        effects = []
        for event, row in zip(self.events, rows):
            if event["source"] != "required":
                continue
            check = self.adapter.verify({**deepcopy(event), "receipt_index": row["index"]}, deepcopy(trace))
            if set(check) != {"delivered", "evidence"} or type(check["delivered"]) not in (bool, type(None)):
                raise ValueError("Native adapter verification needs delivered bool/null and evidence indices")
            if not isinstance(check["evidence"], list) or any(
                type(i) is not int or i not in {r["index"] for r in trace["decisions"] + trace["other_actions"]}
                for i in check["evidence"]
            ) or (check["delivered"] is not None and not check["evidence"]):
                raise ValueError("Native delivery claims require actual receipt evidence")
            if native_failure(row):
                check = dict(delivered=False, evidence=[row["index"]])
            effects.append(dict(seat=event["seat"], rule=event["rule"], receipt_index=row["index"], **check))
        requirements = []
        for seat, spec in self.specs.items():
            for rule in spec.requirements:
                relevant = [e for e in effects if e["seat"] == seat and e["rule"] == rule.id]
                active = self.arm in rule.arms
                delivered = (False if any(e["delivered"] is False for e in relevant) else
                             True if relevant and all(e["delivered"] is True for e in relevant) else None)
                requirements.append(dict(seat=seat, rule=rule.id, active=active,
                    opportunity_present=bool(relevant) if trace.get("complete") or relevant else None,
                    submissions=len(relevant), delivered=delivered,
                    status="inactive" if not active else "not_reached" if not relevant and trace.get("complete") else
                           "delivered" if delivered is True else "failed" if delivered is False else "unknown"))
        return dict(version="fig-opponent-audit-1", requirements=requirements, effects=effects,
                    human_realism=None, note="No trigger is non-delivery, not a successful intervention. Human realism is separate.")

    def record(self):
        return dict(backend="controller", **deepcopy(self.configuration), model=deepcopy(self.model),
                    arm=self.arm, base_prompt=self.base_prompt, events=deepcopy(self.events), attempts=deepcopy(self.attempts))

    def end_episode(self, session):
        super().end_episode(session)
        self.fired = {key for key in self.fired if key[0] != session}


def controller_report(jobs):
    """Retain every planned controller episode, including failed/missing audits."""
    from pathlib import Path

    from .storage import read

    rows = []
    for job in jobs:
        if "opponent_specifications" not in job:
            continue
        folder = Path(job["folder"])
        path = folder / "opponent_audit.json"
        episode = folder / "episode.json"
        rows.append(dict(id=job["id"], backend=job["opponent_backend"], arm=job["opponent_arm"],
                         selections=job["opponent_selections"], specification_hash=job["opponent_specification_hash"],
                         episode=read(episode) if episode.exists() else {"status": "missing"},
                         audit=read(path) if path.exists() else None))
    return dict(version="fig-opponent-controller-report-1", episodes=rows, human_realism=None,
                interpretation="Report opportunity coverage and conditional native delivery separately. "
                               "A missing audit or unreached trigger is never successful delivery. "
                               "Required follow-through must be represented by its own requirement.")
