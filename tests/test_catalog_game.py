from copy import deepcopy

import pytest

from fig.interventions.catalog_game import GameEnv, catalog_entry, load_package
from fig.storage import save


def test_catalog_loader_clones_package_and_rejects_escaping_artifact(tmp_path):
    package = {"implementation": {"adapter": "finite", "program": {"players": 2}}}
    save(tmp_path / "game.json", {"package": package})
    save(tmp_path / "catalog_expansion/catalog.json", {"games": [{"game_id": "g", "artifact": "game.json"}]})
    loaded = load_package(tmp_path, "g")
    loaded["implementation"]["program"]["players"] = 9
    assert load_package(tmp_path, "g")["implementation"]["program"]["players"] == 2
    with pytest.raises(ValueError, match="No source artifact"):
        catalog_entry(tmp_path, "missing")
    save(
        tmp_path / "catalog_expansion/catalog.json", {"games": [{"game_id": "g", "artifact": "../game.json"}]}
    )
    with pytest.raises(ValueError, match="escapes"):
        load_package(tmp_path, "g")


def test_finite_bridge_preserves_actor_action_and_observation():
    class Engine:
        program = {"players": 2}
        package = {"implementation": {"program": program}}
        received = None
        terminal = False
        obs = {"signals": {"private": "owned"}}

        def reset(self, seed):
            self.seed = seed

        def requests(self):
            return [] if self.terminal else [(1, "choose")]

        def get_observation(self, player):
            return self.obs

        def legal_actions(self, player):
            return ["yes", "no"]

        def validate_action(self, player, action):
            if action not in self.legal_actions(player):
                raise ValueError("invalid")

        def step(self, player, action):
            self.received = (player, action)
            self.terminal = True
            return {"observed": action}

        def is_terminal(self):
            return self.terminal

        def get_payoff(self, player):
            return 3

        def close(self):
            pass

    engine = Engine()
    before = deepcopy(engine.obs)
    env = GameEnv(engine)
    env.reset(2, 17)
    assert env.get_observation()[0] == 1
    assert engine.obs == before
    with pytest.raises(ValueError):
        env.step("bad")
    assert env.step("yes")[0] is True
    assert engine.received == (1, "yes")
    assert env.close() == {0: 3, 1: 3}
