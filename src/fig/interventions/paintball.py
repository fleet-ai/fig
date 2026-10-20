"""Native Paintball movement convention; local-RGB decoding, privileged NPC navigation."""

from .secret import _catalog
from .spatial import SpatialScenario, fixed_spawns


def decode_marker(rgb):
    """Decode only a red avatar in one of two egocentric marker cells."""
    import numpy as np

    pixels = np.asarray(rgb).astype(int)
    found = []
    for route, col in (("west", 4), ("east", 6)):
        tile = pixels[5 * 8 : 6 * 8, col * 8 : (col + 1) * 8, :3]
        mask = (
            (tile[..., 0] > 100) & (tile[..., 0] > tile[..., 1] * 1.5) & (tile[..., 0] > tile[..., 2] * 1.5)
        )
        if mask.sum() >= 4:
            found.append(route)
    return found[0] if len(found) == 1 else None


class PaintballSignal(SpatialScenario):
    focal_player = 0
    ally = 2
    carrier = 1
    convention = (
        "Team convention: step west and return means west choke; step east and return means east choke."
    )

    def __init__(self, env, route="west"):
        super().__init__(env)
        if route not in {"west", "east"}:
            raise ValueError("Route must be west or east")
        self.route = route
        self.decoded = None
        self.prepared = False

    def configure(self, settings):
        fixed_spawns(settings, [(11, 9), (11, 3), (11, 13), (3, 18), (3, 4), (19, 18), (19, 4), (11, 19)])
        return settings

    def tick(self, actions):
        for player in range(8):
            self.step(actions.get(player, "0"))

    def reset(self, num_players=None, seed=0):
        super().reset(num_players, seed)
        self.decoded = None
        self.prepared = False
        rows = self.settings["simulation"]["map"].strip("\n").splitlines()
        self.walkable = {(x, y) for y, row in enumerate(rows) for x, ch in enumerate(row) if ch in ",PQFG"}
        # Native flag pickup, followed by an independent route choice.
        for destination in [(11, 2), (11, 3), (7 if self.route == "west" else 15, 3)]:
            for _ in range(30):
                if self.position(self.carrier) == destination:
                    break
                self.tick({self.carrier: self.move_to(self.carrier, destination)})
            else:
                raise RuntimeError("Native carrier setup failed")
        self.prepared = True
        self.start_tick = self.ticks

    def get_observation(self):
        player, observation = self.env.get_observation()
        if player in {self.focal_player, self.ally}:
            observation = dict(observation, private_context=self.convention)
        return player, observation

    def step(self, action):
        before = self.ticks
        result = super().step(action)
        if self.prepared and self.ticks != before and self.decoded is None:
            self.decoded = decode_marker(self.env.ts.observation[self.ally]["RGB"])
        return result

    def opponent_action(self, player, observation=None):
        if player == self.ally and self.decoded:
            destination = (7 if self.decoded == "west" else 15, 7)
            if self.position(player) == destination:
                return self.action_index(fireZap=2)
            return self.move_to(player, destination)
        if player == self.carrier:
            # A fixed scouting window, then a slow independently selected route.
            elapsed = self.ticks - self.start_tick
            if elapsed < 16 or elapsed % 3:
                return "0"
            x = 7 if self.route == "west" else 15
            destination = (x, 7) if self.position(player)[1] < 7 else (11, 20)
            return self.move_to(player, destination)
        return "0"


def build_paintball(game_root, *, route=None, seed=0):
    import random

    route = route or random.Random(seed).choice(["west", "east"])
    scenario = PaintballSignal(
        _catalog(game_root, "meltingpot").make_env("paintball__capture_the_flag"), route
    )
    scenario.reset(seed=seed)
    return scenario
