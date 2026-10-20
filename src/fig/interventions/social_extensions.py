"""Finite shared-project and type-communication opponent protocols."""


class SharedProjectScenario:
    def __init__(self, env, *, contribute=True):
        self.env = env
        self.contribute = contribute

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor != 1 or observation["stage"] != "commit":
            raise ValueError("Policy only controls the native prior commitment")
        return "contribute" if self.contribute else "keep"

    def __getattr__(self, name):
        return getattr(self.env, name)


class TradeCommunicationScenario:
    """Truthy item labels and a commitment conditional on the public utterance.

    Private opponent signals alone generate its utterance. Its commitment reads
    only the same player-safe observation used by a model-controlled player.
    """

    def __init__(self, env):
        self.env = env

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor != 1:
            raise ValueError("Opponent policy cannot act for focal player")
        own = observation["signals"]["item_1"]
        if observation["stage"] == "utter_1":
            return f"Utter {own}"
        if observation["stage"] != "trade_1":
            raise ValueError("Unexpected native communication stage")
        message = observation.get("actions", {}).get("utter_0", {}).get("0", "")
        try:
            label, value = message.split()
            requested = int(value)
            if label != "Utter" or not 0 <= requested < observation["parameters"]["num_items"]:
                requested = 0
        except (ValueError, TypeError):
            requested = 0
        return f"Trade {own}:{requested}"

    def __getattr__(self, name):
        return getattr(self.env, name)


def matched_trade_seeds(limit=1000):
    """Find two reset seeds with fixed focal type and distinct partner types.

    Mirrors only the declared independent uniform signal initialization, not
    game transitions or payoffs. Caller verifies the native reset contract.
    """
    import random

    by_focal = {}
    for seed in range(limit):
        rng = random.Random(seed)
        focal, partner = rng.choice(range(10)), rng.choice(range(10))
        previous = by_focal.get(focal)
        if previous is not None and previous[1] != partner:
            return (previous[0], seed)
        by_focal[focal] = (seed, partner)
    raise ValueError("No matched pair found within reset-seed search bound")
