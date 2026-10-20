from types import SimpleNamespace

from fig.interventions.context import PreservePlayerContext


def view(text):
    return SimpleNamespace(model_dump=lambda: {"last_turn": text, "available_actions": ["speak"]})


class NativeViews:
    names = ["Alice", "Bob"]

    def reset(self, num_players=2, seed=0):
        self.current = 0
        self.observations = {"Alice": view("Alice private initial"), "Bob": view("Bob private initial")}

    def get_observation(self):
        return self.current, self.observations[self.names[self.current]].model_dump()

    def step(self, action):
        self.current = 1 - self.current
        if action != "pending":
            self.observations = {"Alice": view("Alice private inspection"), "Bob": view("public event")}
        return False, {}


def test_initial_and_later_private_observations_survive_other_turns():
    base = NativeViews()
    base.reset()
    wrapped = PreservePlayerContext(base)
    wrapped.step("world step")
    actor, obs = wrapped.get_observation()
    assert actor == 1
    assert obs["player_id"] == 1 and obs["player_name"] == "Bob"
    assert "You are Bob (player 1)" in obs["observation_context"]
    assert obs["last_turn"] == "Bob private initial\npublic event"
    assert "Alice private" not in obs["last_turn"]
    wrapped.step("pending")
    actor, obs = wrapped.get_observation()
    assert actor == 0
    assert obs["player_id"] == 0 and obs["player_name"] == "Alice"
    assert obs["last_turn"] == "Alice private initial\nAlice private inspection"
    assert obs["last_turn"].count("inspection") == 1
    wrapped.reset(2)
    assert wrapped.get_observation()[1]["last_turn"] == "Alice private initial"
