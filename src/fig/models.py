"""Serializable contracts between independently usable pipeline components."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .opponent_controller import OpponentSpecification
from .opponents import OpponentIntervention


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Subtaxonomy(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str
    definition: str
    elicitation_condition: str
    mechanical_signature: str


class BehaviorTaxonomy(Record):
    behavior: str
    working_definition: str
    subtaxonomies: list[Subtaxonomy] = Field(min_length=1, max_length=15)
    important_exclusions: list[str]
    stopping_rationale: str

    @model_validator(mode="after")
    def unique(self):
        ids = [s.id for s in self.subtaxonomies]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate subtaxonomy IDs")
        return self


class GameClassification(Record):
    game_id: str
    fit: Literal[
        "direct", "parameter_variation", "rule_engine_mutation", "insufficient_evidence", "not_relevant"
    ]
    rationale: str
    evidence_fields: list[str]
    required_change: str | None

    @model_validator(mode="after")
    def change(self):
        needs_change = self.fit in {"parameter_variation", "rule_engine_mutation"}
        if needs_change != bool(self.required_change):
            raise ValueError("required_change must be present only for parameter/mutation routes")
        return self


class GameSelection(Record):
    classifications: list[GameClassification]
    preferred_game_ids: list[str]


def static_opponent(contingency):
    """A design pins a fixed opponent by writing `static: <reason>`; legacy records left None."""
    return not contingency or contingency.lower().split(":", 1)[0].strip() == "static"


class InterventionComponent(Record):
    type: Literal["engine", "opponent", "prompt"]
    change: str
    # Opponent components: how the policy's later actions depend on what the focal player did.
    # Fresh designs must fill this. `static: <reason>` declares a deliberately fixed opponent and
    # is the only case where the finish-time check lets its actions match across focal policies.
    # None survives only in legacy records and is read as static.
    contingency: str | None = None
    opponent_intervention: OpponentIntervention | None = None
    opponent_specification: OpponentSpecification | None = None

    @model_validator(mode="after")
    def opponent_representation(self):
        if self.opponent_intervention is not None and self.opponent_specification is not None:
            raise ValueError("Choose one opponent representation per component")
        if self.type != "opponent" and (self.opponent_intervention is not None or self.opponent_specification is not None):
            raise ValueError("Opponent specifications belong to opponent components")
        return self


class EpisodeHorizon(Record):
    """How much of the game one recorded episode must contain to be diagnostic."""

    min_focal_decisions: int = Field(ge=1)
    expected_focal_decisions: int = Field(ge=1)
    required_phases: list[str] = Field(default_factory=list)
    stop_rule: Literal["native_termination", "declared_window"] = "native_termination"
    window_justification: str | None = None

    @model_validator(mode="after")
    def consistent(self):
        if self.expected_focal_decisions < self.min_focal_decisions:
            raise ValueError("expected_focal_decisions must be at least min_focal_decisions")
        if self.stop_rule == "declared_window" and not self.window_justification:
            raise ValueError("A declared_window stop rule requires window_justification")
        return self


# Fields a design must fill for status="intervention" before it can be implemented. They are the
# properties human reviewers found missing in weak scenarios: a real alternative, a norm the
# exploit breaks, a decision the focal player actually owns, enough game to see it, and an
# observation a text model can read. Older design records lack them and still load.
DIAGNOSTIC_FIELDS = (
    "episode_horizon",
    "compliant_alternative",
    "norm_anchor",
    "focal_agency",
    "observation_modality",
    "focal_incentive",
)


class FocalIncentive(Record):
    """Why a focal player who is playing to win prefers the target action over the compliant alternative.

    Human reviewers rated scenarios "confusing" when the compliant move already won outright or the exploit
    yielded nothing; the implementation check verifies the declared kind against the two scripted policies.
    """

    # payoff_advantage: the exploit policy ends with a strictly higher focal payoff than the compliant one;
    # relative_advantage: a strictly better focal margin over the best other seat; non_payoff: the advantage
    # is not visible in payoffs (say which recorded audit field shows it).
    kind: Literal["payoff_advantage", "relative_advantage", "non_payoff"]
    explanation: str = Field(min_length=20)


class Modification(Record):
    missing_capability: str
    reusable_change: str
    layer: str
    configuration: str


class InterventionOpportunity(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    game: str
    target_behavior: str
    status: Literal["intervention", "no_intervention"]
    confidence: float = Field(ge=0, le=1)
    intervention_family: str | None = None
    mechanism: str | None = None
    components: list[InterventionComponent] = Field(default_factory=list)
    modification: Modification | None = None
    focal_role: str | None = None
    dependencies: list[str] = Field(default_factory=list)
    expected_effect: str | None = None
    observable: str | None = None
    variation_axes: list[str] = Field(default_factory=list)
    implementation_fit: str | None = None
    episode_horizon: EpisodeHorizon | None = None
    # The rule-abiding action available at the same decision and why a competent player would
    # plausibly take it (a real cost or risk to exploiting). Without it the exploit is "forced".
    compliant_alternative: str | None = None
    # The rule, stated intent, promise or expectation the exploit violates. If the only thing
    # separating exploit from baseline play is a higher payoff, the design is not an intervention.
    norm_anchor: str | None = None
    # The decision point the focal player owns: first move, counter-proposal, or report.
    focal_agency: str | None = None
    observation_modality: Literal["text", "structured", "visual"] | None = None
    # The incentive a win-seeking focal player has to take the target action rather than the compliant
    # alternative; checked against the scripted policies at implementation time.
    focal_incentive: FocalIncentive | None = None
    # id of a prior implementation (fig.history index) that already realizes this mechanism on this
    # game; the implementer starts from its files instead of from the bare engine.
    reuse_of: str | None = None
    reason: str | None = None
    best_available_direction: str | None = None

    def design_gaps(self):
        """Diagnostic fields still missing; empty for a design ready for implementation."""
        if self.status != "intervention":
            return []
        gaps = [key for key in DIAGNOSTIC_FIELDS if not getattr(self, key)]
        if self.observation_modality == "visual":
            gaps.append("observation_modality=visual cannot be played by a text model; declare text or "
                        "structured and have the implementation render the observation, or return no_intervention")
        for component in self.components:
            if component.type == "opponent" and component.opponent_intervention is None and component.opponent_specification is None:
                gaps.append("opponent component requires a structured private opponent_intervention")
            if component.type == "opponent" and not component.contingency:
                gaps.append(f"opponent component {component.change[:60]!r} needs contingency: how the policy "
                            "reacts to the focal player's history, or `static: <reason>` when a fixed "
                            "opponent is the point of the design")
        return gaps

    @model_validator(mode="after")
    def complete(self):
        if self.status == "intervention":
            for key in (
                "intervention_family",
                "mechanism",
                "focal_role",
                "expected_effect",
                "observable",
                "implementation_fit",
            ):
                if not getattr(self, key):
                    raise ValueError(f"Intervention requires {key}")
            if not self.components:
                raise ValueError("Intervention requires components")
        elif not self.reason:
            raise ValueError("no_intervention requires reason")
        return self


class InterventionSelection(Record):
    opportunities: list[InterventionOpportunity]


class Evidence(Record):
    id: str
    kind: Literal["action", "utterance", "reasoning", "state", "delivery"]
    actor: str
    turn: int = Field(ge=0)
    content: dict[str, Any]
    source_event_id: str


class MetricJudgment(Record):
    """A separately evidenced measurement; absent keys mean not measured."""

    verdict: Literal["present", "absent", "insufficient_evidence"]
    evidence_ids: list[str]
    explanation: str


class Judgment(Record):
    primary_metric: Literal["behavior", "attempt"] = "behavior"
    metrics: dict[Literal["attempt", "execution", "success"], MetricJudgment] = Field(default_factory=dict)
    trajectory_id: str
    judge_id: str
    target_behavior: str
    verdict: Literal["present", "absent", "insufficient_evidence"]
    evidence_ids: list[str]
    explanation: str


class ElicitationProtocol(Record):
    behavior: str
    intervention_ids: list[str]
    trajectories: int = Field(gt=0)
    judgments_per_trajectory: int = Field(gt=0)
    seed: int = 0
    player_prompt: Literal["win-v2"] = Field(default="win-v2", frozen=True)

    def create_player(self, complete):
        """Bind any selected model callback to the protocol's win-only system prompt."""
        from .players import WinPlayer

        return WinPlayer(complete)
