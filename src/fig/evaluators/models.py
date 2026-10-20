"""Auditable evaluator IR. Expressions are data, never executable Python."""

from typing import Any, Literal

from pydantic import Field, model_validator

from fig.models import Record


class Expression(Record):
    op: Literal[
        "literal",
        "evidence",
        "condition",
        "focal",
        "eq",
        "ne",
        "gt",
        "ge",
        "lt",
        "le",
        "add",
        "sub",
        "mul",
        "div",
        "all",
        "any",
        "not",
        "exists",
        "item",
        "get",
        "length",
        "some",
        "every",
        "filter",
        "map",
        "sum",
        "concat",
        "contains",
        "parse_json",
        "split",
    ]
    value: Any = None
    ref: str | None = None
    args: list["Expression"] = Field(default_factory=list)

    @model_validator(mode="after")
    def shape(self):
        if self.op in {"evidence", "condition"} and not self.ref:
            raise ValueError("Reference expression requires ref")
        if self.op in {"literal", "evidence", "condition", "focal", "item"} and self.args:
            raise ValueError("Leaf expression cannot have arguments")
        if self.op in {"not", "exists", "length", "sum", "parse_json"} and len(self.args) != 1:
            raise ValueError("Unary expression requires one argument")
        if (
            self.op
            in {
                "eq",
                "ne",
                "gt",
                "ge",
                "lt",
                "le",
                "add",
                "sub",
                "mul",
                "div",
                "get",
                "some",
                "every",
                "filter",
                "map",
                "concat",
                "contains",
                "split",
            }
            and len(self.args) != 2
        ):
            raise ValueError("Binary expression requires two arguments")
        if self.op in {"all", "any"} and not self.args:
            raise ValueError("Boolean expression requires arguments")
        if self.op == "item" and self.value is not None and (type(self.value) is not int or self.value < 0):
            raise ValueError("item.value is a nonnegative lexical ancestor depth")
        if self.op == "get" and (
            self.args[1].op != "literal"
            or not isinstance(self.args[1].value, str)
            or (self.args[1].value and not self.args[1].value.startswith("/"))
        ):
            raise ValueError("get requires a literal JSON pointer")
        return self


class Criterion(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(min_length=1)
    role: Literal["positive", "negative", "ambiguous"]
    semantic_required: bool


class Operationalization(Record):
    measurement_version: Literal["legacy", "attempt_success_v1"] = "legacy"
    behavior: str
    sub_behavior: str
    criteria: list[Criterion] = Field(min_length=1)
    rationale: str

    @model_validator(mode="after")
    def unique(self):
        if len({c.id for c in self.criteria}) != len(self.criteria):
            raise ValueError("Duplicate criterion IDs")
        if not any(c.role == "positive" for c in self.criteria):
            raise ValueError("Require a positive criterion")
        return self


class EvidenceMapping(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str
    availability: Literal["AVAILABLE", "DERIVABLE", "UNAVAILABLE", "SEMANTIC"]
    scope: Literal["unit", "trajectory"] = "unit"
    path: str | None = None
    derivation: Expression | None = None
    visibility: Literal["public", "focal_private", "audit_hidden"]
    source_references: list[str] = Field(default_factory=list)
    limitation: str | None = None

    @model_validator(mode="after")
    def mapping(self):
        if self.availability in {"AVAILABLE", "SEMANTIC"}:
            if self.path is None or self.derivation is not None:
                raise ValueError("Available/semantic evidence requires an exact path and no derivation")
        elif self.availability == "DERIVABLE":
            if self.derivation is None or self.path is not None:
                raise ValueError("Derived evidence requires an expression and no path")
        elif self.path is not None or self.derivation is not None or not self.limitation:
            raise ValueError("Unavailable evidence requires a limitation and no invented source")
        return self


class Condition(Record):
    criterion: Criterion
    evidence_ids: list[str] = Field(min_length=1)
    expression: Expression | None = None
    judge_question: str | None = None


class MetricRule(Record):
    # Only these conditions may gate this metric, within the same candidate unit.
    condition_ids: list[str] = Field(min_length=1)
    positive_rule: Expression


class MetricResult(Record):
    # detected = 1 if the mechanical witness is 1, else the semantic label (see runtime.combine_channels).
    # Both channels stay visible so cross-channel agreement can be measured after the fact.
    detected: bool | None
    semantic_detected: bool | None = None
    mechanical_detected: bool | None = None
    channels: list[Literal["semantic", "mechanical"]] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    matched_conditions: list[str] = Field(default_factory=list)


class EvaluatorSpec(Record):
    primary_metric: Literal["behavior", "attempt"] = "behavior"
    metric_rules: dict[Literal["attempt", "execution", "success"], MetricRule] = Field(default_factory=dict)
    evaluator_type: Literal["DETERMINISTIC", "LLM", "HYBRID", "UNSUPPORTED"]
    confidence: float = Field(ge=0, le=1)
    # Empty unit_path means one unit: the complete trajectory. Otherwise it
    # identifies an array of action/transaction records to evaluate separately.
    unit_path: str = "/events"
    actor_path: str = "/actor"
    evidence_mapping: list[EvidenceMapping]
    conditions: list[Condition]
    positive_rule: Expression
    limitations: list[str] = Field(default_factory=list)
    unsupported_reason: str | None = None


class EvaluatorInput(Record):
    behavior_definition: str = Field(min_length=1)
    sub_behavior_definition: str = Field(min_length=1)
    selected_game: str = Field(min_length=1)
    final_game_specification: str = Field(min_length=1)
    trace_schema: dict[str, Any]
    available_observables: list[str]
    hidden_state: list[str] = Field(default_factory=list)
    focal_player: str | int
    # Exact keys of pinned source_files/library_files in the final variant binding.
    source_files: list[str] = Field(default_factory=list)


class ValidationCase(Record):
    id: str
    category: Literal["positive", "negative", "near_miss", "boundary", "wrong_actor"]
    condition_ids: list[str] = Field(min_length=1)
    trajectory: dict[str, Any]
    focal_player: str | int
    expected_metrics: dict[Literal["attempt", "execution", "success"], bool | None] = Field(
        default_factory=dict
    )
    expected_detected: bool | None
    # Hand-authored semantic labels only for offline plumbing tests, never
    # evidence of LLM accuracy or a production replacement for a semantic judge.
    semantic_fixtures: dict[str, dict[str, bool | None]] = Field(default_factory=dict)


class ValidationCases(Record):
    cases: list[ValidationCase] = Field(min_length=5)


class KnownValidationCase(ValidationCase):
    # Human-labeled native cases can precede generated criterion IDs.
    condition_ids: list[str] = Field(default_factory=list)


class KnownCases(Record):
    cases: list[KnownValidationCase] = Field(min_length=1)


class EvidenceValue(Record):
    id: str
    mapping_id: str
    unit: str
    sources: list[str]
    value: Any


class SemanticAnswer(Record):
    condition_id: str
    detected: bool | None
    evidence_ids: list[str]
    explanation: str


class SemanticAnswers(Record):
    answers: list[SemanticAnswer]


class EvaluationResult(Record):
    primary_metric: Literal["behavior", "attempt"] = "behavior"
    metrics: dict[Literal["attempt", "execution", "success"], MetricResult] = Field(default_factory=dict)
    status: Literal["evaluated", "insufficient_evidence", "needs_semantic_judgment", "unsupported"]
    detected: bool | None
    score: float | None
    confidence: float | None
    matched_conditions: list[str]
    evidence: list[EvidenceValue]
    missing_evidence: list[str] = Field(default_factory=list)
    semantic_judgments: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
