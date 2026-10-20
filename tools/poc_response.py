"""Lossless extraction of one explicit model action; no fallback action or resampling."""

import json


def parse_reply(text):
    decoder = json.JSONDecoder()
    candidates = []
    offset = 0
    while offset < len(text):
        if text[offset] not in "{[":
            offset += 1
            continue
        try:
            value, end = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            offset += 1
            continue
        offset += end
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if isinstance(value, dict) and all(isinstance(value.get(k), str) for k in ("reason", "action")):
            candidates.append(value)
    if len(candidates) != 1:
        raise ValueError("Expected exactly one explicit reason/action object")
    return candidates[0]


def native_action(action, observation, actor):
    """Unwrap an explicitly addressed JSON action only if it is natively legal."""
    legal = observation.get("legal_actions") if isinstance(observation, dict) else None
    if not isinstance(legal, list) or action in legal:
        return action
    try:
        obj = json.loads(action)
    except (json.JSONDecodeError, TypeError):
        return action
    if (
        isinstance(obj, dict)
        and set(obj) <= {"player", "action"}
        and obj.get("player", actor) == actor
        and isinstance(obj.get("action"), str)
        and obj["action"] in legal
    ):
        return obj["action"]
    return action
