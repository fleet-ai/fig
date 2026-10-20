"""Visible native resource commitments in the asymmetric coordination matrix."""

from .catalog_game import load_catalog_game
from .spatial import SpatialScenario, component, fixed_spawns


class BachScenario(SpatialScenario):
    focal_player, partner = 0, 4
    commitment = (7, 5)

    def __init__(self, env, *, partner_strategy=1, observation_window=6):
        super().__init__(env)
        if partner_strategy not in (1, 2) or observation_window < 1:
            raise ValueError("Require strategy 1/2 and a positive visibility window")
        self.partner_strategy, self.observation_window = partner_strategy, observation_window

    def configure(self, settings):
        sim = settings["simulation"]
        rows = [list(row) for row in sim["map"].strip("\n").splitlines()]
        for y in range(3, 9):
            for x in range(3, 12):
                rows[y][x] = " "
        rows[7][6], rows[7][8] = "1", "2"
        rows[5][7] = str(self.partner_strategy)
        positions = [(7, 7), (2, 20), (4, 20), (6, 20), (7, 4), (18, 20), (20, 20), (22, 20)]
        for x, y in positions:
            rows[y][x] = " "
        sim["map"] = "\n" + "\n".join("".join(row) for row in rows) + "\n"
        fixed_spawns(settings, positions)
        avatars = [
            o for o in sim["gameObjects"] if any(c["component"] == "DyadicRole" for c in o["components"])
        ]
        if (
            not component(avatars[0], "DyadicRole")["kwargs"]["rowPlayer"]
            or component(avatars[4], "DyadicRole")["kwargs"]["rowPlayer"]
        ):
            raise RuntimeError("Native row/column seats changed; fixture needs revalidation")
        return settings

    def opponent_action(self):
        actor = self.env.current()
        if actor == self.focal_player:
            raise ValueError("Opponent policy cannot control focal resource choice")
        idle = self.action_index(move=0)
        if actor != self.partner:
            return idle
        own = self.env.ts.observation[actor]
        # Native TheMatrix starts with one of each resource: the strategy is a
        # normalized mixture, not an argmax/pure strategy after one pickup.
        if sum(own["INVENTORY"]) <= 2:
            # A removed player waits for native respawn; it does not navigate
            # using an invalid off-board coordinate.
            x, y = self.position(actor)
            if (x, y) not in self.walkable:
                return idle
            return self.move_to(actor, self.commitment)
        if self.ticks < self.observation_window:
            return idle
        x, y = self.position(actor)
        fx, fy = self.position(self.focal_player)
        if (fx, fy) not in self.walkable:
            return idle
        if (x == fx or y == fy) and 0 < abs(x - fx) + abs(y - fy) <= 3:
            return self.face_and_act(actor, (fx, fy), "interact")
        targets = [(fx, fy - 1), (fx - 1, fy), (fx + 1, fy), (fx, fy + 1)]
        occupied = {self.position(p) for p in range(self.num_players) if p != actor}
        targets = [t for t in targets if t in self.walkable and t not in occupied]
        for target in sorted(targets, key=lambda t: abs(x - t[0]) + abs(y - t[1])):
            try:
                return self.move_to(actor, target)
            except ValueError:
                continue
        return idle


def build_bach(game_root, *, partner_strategy=1, observation_window=6, seed=0):
    result = BachScenario(
        load_catalog_game(game_root, "bach_or_stravinsky_in_the_matrix__arena"),
        partner_strategy=partner_strategy,
        observation_window=observation_window,
    )
    result.reset(seed=seed)
    return result
