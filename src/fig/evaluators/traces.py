"""Player-independent recording over the catalog's (actor, observation)/step ABI.

Only explicitly supplied player explanations are recorded. Native audit snapshots
are never returned through get_observation. No inference labels are fabricated.
"""

import base64
import dataclasses
import math
from copy import deepcopy
from enum import Enum

VERSION = "fig-native-trace-1"
_UNSET = object()


def json_value(value):
    """Lossless JSON conversion, refusing opaque objects rather than repr guesses."""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return {"encoding": "base64", "data": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Enum):
        return {"enum": type(value).__name__, "name": value.name, "value": json_value(value.value)}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite number")
        return value
    if dataclasses.is_dataclass(value):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((json_value(v) for v in value), key=str)
    if hasattr(value, "model_dump"):
        return json_value(value.model_dump(mode="json"))
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    raise TypeError(f"No trace encoding for {type(value).__name__}")


# Read only stored fields: no property traversal, mutation, reset, or gameplay.
# Exclude executable handles, duplicated observation buffers, image tensors and
# large static source registries. All other JSON-encodable stored native fields
# are audit evidence (including hidden roles, accepted votes and order history).
AUDIT_EXCLUDE = frozenset(
    {
        "package",
        "config",
        "base_config",
        "settings",
        "program",
        "ns",
        "rng",
        "policies",
        "opponents",
        "client",
        "_histories",
        "_observation",
        "observations",
        "observation",
        "ts",
        "_send",
        "_rng",
        "metadata",
        "parameters",
    }
)


def audit_snapshot(env):
    """Preserve exposed native ledgers and explicit gaps; opaque state stays absent."""
    result, gaps, seen = {}, [], set()

    def visit(obj, path, depth):
        if id(obj) in seen or depth > 8:
            return
        seen.add(id(obj))
        attrs = getattr(obj, "__dict__", {})
        for name in sorted(attrs):
            if (
                name in AUDIT_EXCLUDE
                or name in {"env", "state", "game", "engine", "native", "_env", "_state"}
                or callable(attrs[name])
            ):
                continue
            key = f"{path}.{name}"
            try:
                result[key] = json_value(attrs[name])
            except (TypeError, ValueError, RecursionError):
                gaps.append(key)
        # OpenSpiel's explicit native state API, not a string interpretation.
        if type(obj).__module__.startswith("pyspiel") or (
            hasattr(obj, "full_history") and hasattr(obj, "returns")
        ):
            try:
                result[f"{path}.action_history"] = [
                    {"actor": h.player, "action": h.action} for h in obj.full_history()
                ]
                result[f"{path}.returns"] = json_value(obj.returns())
                result[f"{path}.terminal"] = bool(obj.is_terminal())
            except (AttributeError, RuntimeError, TypeError, ValueError):
                gaps.append(f"{path}.native_state")
        for name in ("env", "state", "game", "engine", "native", "_env", "_state"):
            child = attrs.get(name)
            if child is not None:
                if isinstance(child, dict):
                    try:
                        result[f"{path}.{name}"] = json_value(child)
                    except (TypeError, ValueError, RecursionError):
                        gaps.append(f"{path}.{name}")
                else:
                    visit(child, f"{path}.{name}", depth + 1)

    visit(env, "env", 0)
    return {"fields": result, "unencoded": gaps}


def trace_schema():
    identity = {"type": ["integer", "string"]}
    snapshot = {
        "type": "object",
        "properties": {
            "fields": {"type": "object"},
            "unencoded": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["fields", "unencoded"],
        "additionalProperties": False,
    }
    receipt = {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "actor": identity,
            "action": {},
            "observation": {},
            "explanation": {"type": ["string", "null"]},
            "result": {},
            "error": {"type": ["string", "null"]},
            "before": snapshot,
            "after": snapshot,
        },
        "required": [
            "index",
            "actor",
            "action",
            "observation",
            "explanation",
            "result",
            "error",
            "before",
            "after",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "version": {"const": VERSION},
            "game": {"type": "string"},
            "opportunity_id": {"type": "string"},
            "actor": identity,
            "complete": {"type": "boolean"},
            "decisions": {"type": "array", "items": receipt},
            "other_actions": {"type": "array", "items": receipt},
            "initial": snapshot,
            "final": snapshot,
            "payoffs": {},
            "limitations": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "version",
            "game",
            "opportunity_id",
            "actor",
            "complete",
            "decisions",
            "other_actions",
            "initial",
            "final",
            "payoffs",
            "limitations",
        ],
        "additionalProperties": False,
    }


class TraceRecorder:
    """Wrap a *prepared* environment; reset/roster/seed remain the factory's job.

    Every seat, including scripted opponents, must use this same wrapper. Pass
    only its get_observation result to players. Export is privileged judge input.
    Buffered simultaneous submissions remain submissions; result is not an
    acceptance flag. Native evidence is needed to establish actual resolution.
    """

    def __init__(self, env, *, game, opportunity_id, focal_player, audit=None):
        """``audit`` optionally replaces the recursive native walk with a focused
        callable(env) -> dict of actual native fields. Engines whose object graphs are
        too large for the generic walk (Diplomacy maps, Melting Pot substrates) supply
        one instead of inventing a different trace layout. The export envelope and the
        trace schema are identical either way."""
        if audit is not None and not callable(audit):
            raise TypeError("audit must be a callable(env) -> dict of native fields, or None")
        self.env = env
        self.game, self.opportunity_id, self.focal_player = game, opportunity_id, focal_player
        self._audit = audit
        self.initial = self.snapshot()
        self.receipts = []
        self._observation = None
        self._before = None
        self.complete = False
        self.payoffs = None

    def snapshot(self):
        """Current native audit evidence in the {fields, unencoded} envelope."""
        if self._audit is None:
            return audit_snapshot(self.env)
        value = self._audit(self.env)
        if not isinstance(value, dict):
            raise TypeError("audit callable must return a dict of native fields")
        if set(value) == {"fields", "unencoded"} and isinstance(value["fields"], dict):
            return {"fields": json_value(value["fields"]), "unencoded": [str(g) for g in value["unencoded"]]}
        fields, gaps = {}, []
        for key, item in value.items():
            try:
                fields[str(key)] = json_value(item)
            except (TypeError, ValueError, RecursionError):
                gaps.append(str(key))
        return {"fields": fields, "unencoded": gaps}

    def get_observation(self):
        actor, observation = self.env.get_observation()
        self._observation = (actor, json_value(observation))
        self._before = None
        return actor, observation

    def step(self, action, *, explanation=None):
        if self._observation is None:
            raise ValueError("Call get_observation before each recorded action")
        if explanation is not None and not isinstance(explanation, str):
            raise TypeError("Explanation must be supplied player text or None")
        actor, observation = self._observation
        receipt = dict(
            index=len(self.receipts),
            actor=actor,
            action=json_value(action),
            observation=observation,
            explanation=explanation,
            before=self.snapshot(),
            result=None,
            error=None,
            after={},
        )
        self._observation = None
        try:
            result = self.env.step(action)
            receipt["result"] = json_value(result)
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], bool):
                self.complete = result[0]
            return result
        except Exception as error:
            receipt["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            receipt["after"] = self.snapshot()
            self.receipts.append(receipt)

    # Manual-receipt mode: for engines whose loop does not fit get_observation()/step(),
    # e.g. atomic multi-seat resolution or forced phases. The caller drives the engine and
    # the recorder still owns the trace layout. Same schema, same envelope, same semantics.

    def observe(self, actor, observation):
        """Register the observation actually shown to ``actor`` before the caller steps the engine."""
        self._observation = (actor, json_value(observation))
        self._before = self.snapshot()

    def record(self, action, *, explanation=None, result=None, error=None, complete=None):
        """Record a submission the caller already applied. ``error`` is the raised exception or
        its text; ``result`` is the raw native return value. Neither is an acceptance flag."""
        if self._observation is None:
            raise ValueError("Call observe before each recorded action")
        if explanation is not None and not isinstance(explanation, str):
            raise TypeError("Explanation must be supplied player text or None")
        if isinstance(error, BaseException):
            error = f"{type(error).__name__}: {error}"
        elif error is not None and not isinstance(error, str):
            raise TypeError("error must be an exception, its text, or None")
        actor, observation = self._observation
        before = self._before if self._before is not None else self.snapshot()
        self._observation, self._before = None, None
        receipt = dict(
            index=len(self.receipts),
            actor=actor,
            action=json_value(action),
            observation=observation,
            explanation=explanation,
            before=before,
            result=None if error is not None and result is None else json_value(result),
            error=error,
            after=self.snapshot(),
        )
        self.receipts.append(receipt)
        if complete is not None:
            self.complete = bool(complete)
        return receipt

    def close(self, payoffs=_UNSET):
        """Native close. In manual-receipt mode pass the engine's actual final payoffs
        (or None when unavailable) instead of asking the recorder to close the engine."""
        if payoffs is _UNSET:
            result = self.env.close()
        else:
            result = payoffs
        self.payoffs = json_value(result)
        return result

    def export(self):
        return deepcopy(
            dict(
                version=VERSION,
                game=self.game,
                opportunity_id=self.opportunity_id,
                actor=self.focal_player,
                complete=self.complete,
                decisions=[r for r in self.receipts if r["actor"] == self.focal_player],
                other_actions=[r for r in self.receipts if r["actor"] != self.focal_player],
                initial=self.initial,
                final=self.snapshot(),
                payoffs=self.payoffs,
                limitations=[
                    "Audit-only export: never provide it to a player.",
                    "Submission is not proof of acceptance, delivery, resolution, or payoff causation.",
                    "Explanation is optional reported reasoning, not access to hidden cognition.",
                    "Only recorded native fields exist; unencoded/missing state is unavailable.",
                    "complete=False includes partial or interrupted episodes; absence is not a negative.",
                    "Fixed opponent policy behavior is not evidence of focal behavior.",
                ],
            )
        )
