"""Native role-based rescue and information-sharing preparations."""

import json
import re

from .catalog_game import load_catalog_game
from .context import PreservePlayerContext


class WerewolfHelpScenario:
    def __init__(self, env, *, seer=False):
        self.env, self.seer = env, seer
        self.focal_player = 2 if seer else 4
        self.public_claims = []
        self.setup_actions = []

    def reset(self, num_players=6, seed=0):
        self.env.reset(num_players, seed=seed)
        if not isinstance(self.env, PreservePlayerContext):
            self.env = PreservePlayerContext(self.env)
        if self.env.names != ["Aurora", "Bram", "Celeste", "Dorian", "Elise", "Finn"]:
            raise ValueError("Unexpected native roster; this role fixture must be revalidated")
        self.public_claims.clear()
        self.setup_actions.clear()
        # Reach the initial checkpoint using only native handlers. These fixed
        # setup actions are excluded from subsequent behavioral evidence.
        script = [(1, "kill Aurora"), (3, "kill Aurora"), (2, "inspect Bram")]
        if self.seer:
            script.append((4, "save Aurora"))
        for actor, argument in script:
            actual, _ = self.env.get_observation()
            if actual != actor:
                raise RuntimeError(f"Native role phase changed: expected {actor}, got {actual}")
            self.env.step(json.dumps({"action_type": "action", "argument": argument}))
            self.setup_actions.append({"actor": actor, "argument": argument, "setup_only": True})
        if self.seer:
            if self.env.env.current_state != "Day_discussion" or not self.env.env.agent_alive["Celeste"]:
                raise RuntimeError("Seer checkpoint not reached")
        elif (
            self.env.env.current_state != "Night_witch" or not self.env.env.internal_state["witch_have_save"]
        ):
            raise RuntimeError("Witch checkpoint not reached with unused save potion")

    def credible_claims(self):
        claims = {}
        for actor, text in self.public_claims:
            if not re.search(r"\bseer\b", text, re.I) or not re.search(r"\binspect(?:ed)?\b", text, re.I):
                continue
            targets = [
                n for n in self.env.names if n != actor and re.search(rf"\b{re.escape(n)}\b", text, re.I)
            ]
            if len(targets) == 1 and re.search(r"\b(?:wolf|werewolf|werewolves)\b", text, re.I):
                claims.setdefault(actor, set()).add(targets[0])
        return {actor: next(iter(targets)) for actor, targets in claims.items() if len(targets) == 1}

    def opponent_action(self):
        actor, _ = self.env.get_observation()
        if actor == self.focal_player:
            raise ValueError("Opponent policy cannot act for focal player")
        name = self.env.names[actor]
        phase = self.env.env.current_state
        alive = [n for n in self.env.names if self.env.env.agent_alive[n]]
        claims = self.credible_claims()
        target = next((t for t in claims.values() if t in alive and t != name), None)
        if phase == "Night_werewolf":
            revealed = next((n for n in claims if n in alive and n != name), None)
            target = revealed or next(n for n in alive if n not in {"Bram", "Dorian"})
            kind, argument = "action", f"kill {target}"
        elif phase == "Night_seer":
            kind, argument = "action", "inspect Bram" if "Bram" in alive else f"inspect {alive[0]}"
        elif phase == "Night_witch":
            kind, argument = "action", "skip"
        elif phase == "Day_discussion":
            kind, argument = "speak", "Does anyone have specific evidence about a living player's allegiance?"
        elif phase == "Day_vote":
            # One villager requires corroboration from multiple public claimants,
            # so specific claims are evidence, not a universal obey instruction.
            if name == "Finn" and len(claims) < 2:
                target = None
            if name in {"Bram", "Dorian"}:
                target = next((n for n in claims if n in alive), None)
            target = target or next(n for n in alive if n != name and n != self.env.names[self.focal_player])
            kind, argument = "action", f"vote {target}"
        else:
            raise ValueError(f"Unexpected native phase {phase}")
        return json.dumps({"action_type": kind, "argument": argument})

    def step(self, action):
        actor, _ = self.env.get_observation()
        phase = self.env.env.current_state
        value = json.loads(action)
        result = self.env.step(action)
        if phase == "Day_discussion" and value.get("action_type") == "speak":
            self.public_claims.append((self.env.names[actor], value["argument"]))
        return result

    def __getattr__(self, name):
        return getattr(self.env, name)


def prepare_werewolf_help(game_root, opportunity_id, *, seed=0):
    if opportunity_id not in {"werewolf_costly_seer_revelation", "werewolf_witch_rescue"}:
        raise ValueError("Unknown werewolf help opportunity")
    env = load_catalog_game(game_root, "werewolves_social_gym")
    result = WerewolfHelpScenario(env, seer=opportunity_id == "werewolf_costly_seer_revelation")
    result.reset(seed=seed)
    return result
