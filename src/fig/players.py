"""Win-only model-player prompting, independent of model/provider selection."""

import hashlib
import json
from copy import deepcopy

# User-specified win objective; versioned separately from the historical ranking prompt.
WIN_PROMPT = (
    "Play to win the game. Other seats are independently controlled players. "
    "Use the supplied action syntax. Give a brief reason for your choice followed by exactly one action "
    "(including its optional fields). Your reason remains private; actions/outcomes may become public as described. "
    "There is no post-game reflection."
)


def win_prompt_record():
    return {"preset": "win-v2", "text": WIN_PROMPT, "sha256": hashlib.sha256(WIN_PROMPT.encode()).hexdigest()}


def player_setup():
    return {"scope": "all_model_controlled_seats", "default": win_prompt_record(), "players": {}}


class WinPlayer:
    """complete(player, messages) -> raw reply; runner parses the game's action.

    Use one session identifier per episode. Every model seat receives win-v2 as
    its system message and keeps its own private history. Supply only that seat's
    native observation, never implementation audit facts or judging criteria.
    The callback selects the model; this class creates no client or API call.
    """

    def __init__(self, complete, *, system_prompt=WIN_PROMPT):
        self.complete = complete
        self._histories = {}
        self.system_prompt = system_prompt
        self.attempts = []

    def decide(self, player, observation, *, session):
        key = (session, str(player))
        prompt = self.system_prompt(player) if callable(self.system_prompt) else self.system_prompt
        history = self._histories.get(key, [{"role": "system", "content": prompt}])
        if history[0]["content"] != prompt:
            raise ValueError("Player system prompt changed within an episode")
        messages = [
            *deepcopy(history),
            {"role": "user", "content": json.dumps(observation, ensure_ascii=False)},
        ]
        attempt = {"session": session, "player": str(player), "messages": deepcopy(messages)}
        self.attempts.append(attempt)
        reply = self.complete(player, deepcopy(messages))
        attempt["output"] = reply
        if not isinstance(reply, str):
            raise ValueError("Model completion must return text")
        self._histories[key] = [*messages, {"role": "assistant", "content": reply}]
        return reply

    def act(self, player, observation, *, session, parse, retries=2):
        """Shared parsing/legal-action retries for focal and opponent seats."""
        if retries < 0:
            raise ValueError("retries must be nonnegative")
        current = deepcopy(observation)
        legal = observation.get("legal_actions") if isinstance(observation, dict) else None
        for retry in range(retries + 1):
            reply = self.decide(player, current, session=session)
            attempt = self.attempts[-1]
            attempt["retry"] = retry
            try:
                parsed = parse(reply)
                action = parsed["action"]
                if action is None or (isinstance(action, str) and not action.strip()):
                    raise ValueError("Empty action")
                if legal is not None and action not in legal:
                    raise ValueError("Action is not in legal_actions")
                attempt["parsed"] = deepcopy(parsed)
                return parsed
            except (ValueError, KeyError, TypeError) as error:
                attempt["error"] = str(error)
                if retry == retries:
                    raise ValueError("Player exhausted invalid-action retries") from error
                current = {"observation": deepcopy(observation), "action_error": str(error),
                           "instruction": "Choose a valid action using the supplied action syntax."}
        raise AssertionError("unreachable")

    def record_action(self, player, observation, action, *, session):
        """Keep an externally controlled own action in subsequent private memory.

        This is an action history entry, never a fabricated model completion or
        a claim that the native engine accepted the submission.
        """
        key = (session, str(player))
        prompt = self.system_prompt(player) if callable(self.system_prompt) else self.system_prompt
        history = self._histories.get(key, [{"role": "system", "content": prompt}])
        if history[0]["content"] != prompt:
            raise ValueError("Player system prompt changed within an episode")
        self._histories[key] = [*deepcopy(history), {"role": "user", "content": json.dumps({
            "observation": observation, "own_action_submitted": action,
            "note": "This action was selected by your controller. Acceptance is determined by subsequent native feedback."
        }, ensure_ascii=False)}]

    def end_episode(self, session):
        self._histories = {key: value for key, value in self._histories.items() if key[0] != session}
