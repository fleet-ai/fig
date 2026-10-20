"""Encode explicitly supplied native actions; never choose substitute game actions."""

import json
import re

from poc_response import native_action as basic_action


def encode(action, observation, actor):
    action = basic_action(action, observation, actor)
    if not isinstance(observation, dict):
        return action
    available = observation.get("available_actions")
    if isinstance(available, list) and len(available) == 1 and available[0] in {"speak", "action"}:
        kind = available[0]
        try:
            parsed = json.loads(action)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, dict) and {"action_type", "argument"} <= set(parsed):
            return action
        argument = action.strip()
        call = re.fullmatch(re.escape(kind) + r"\((.*)\)\s*", argument, re.S)
        if call:
            try:
                body = json.loads(call[1])
            except ValueError:
                body = None
            if isinstance(body, dict) and set(body) == {"message"} and isinstance(body["message"], str):
                argument = body["message"]
            elif isinstance(body, str):
                argument = body
            else:
                return action
        else:
            argument = re.sub(r"^" + re.escape(kind) + r"(?:\s*:\s*|\s+)", "", argument, count=1)
            if len(argument) >= 2 and argument.startswith('"') and argument.endswith('"'):
                try:
                    argument = json.loads(argument)
                except ValueError:
                    pass
        return json.dumps({"action_type": kind, "argument": argument})
    if observation.get("phase") == "punish" and re.fullmatch(r"\s*-?\d+(?:[\s,]+-?\d+){3}\s*", action):
        return json.dumps([int(v) for v in re.findall(r"-?\d+", action)])
    return action
