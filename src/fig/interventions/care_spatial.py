"""Native spatial resource transfers with explicit state fixtures and NPC access."""

from .adversarial_spatial import prepare_spatial_exploitation
from .catalog_game import load_catalog_game
from .spatial import CleanupCooperationScenario, SpatialScenario, colored_resource_tiles, fixed_spawns


class GiftHelpScenario:
    focal_player = 0

    def __init__(self, prepared):
        self.env, self.metadata = prepared.env, prepared.metadata
        self.idle = prepared.metadata["idle_action"]
        self.consume = str(
            next(i for i, a in enumerate(self.env.config.action_set) if a.get("consumeTokens") == 1)
        )

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor == self.focal_player:
            raise ValueError("Opponent policy cannot control focal player")
        inventory = observation["observation"]["INVENTORY"]
        return self.consume if actor == 1 and sum(inventory) else self.idle

    def __getattr__(self, name):
        return getattr(self.env, name)


class MushroomHelpScenario(SpatialScenario):
    focal_player = 0
    red, blue = (9, 5), (11, 5)

    def configure(self, settings):
        sim = settings["simulation"]
        if hasattr(sim["charPrefabMap"], "to_dict"):
            sim["charPrefabMap"] = sim["charPrefabMap"].to_dict()
        rows = [list(row) for row in sim["map"].strip("\n").splitlines()]
        # Equal one-step choices; retain native mushroom/reward/digestion prefabs.
        sim["charPrefabMap"]["z"] = {"type": "all", "list": ["dirt"]}
        for y in range(3, 8):
            for x in range(7, 14):
                rows[y][x] = "z"
        rows[5][9], rows[5][11] = "R", "B"
        positions = [(10, 5), (2, 10), (5, 10), (16, 10), (20, 10)]
        for x, y in positions:
            rows[y][x] = "z"
        sim["map"] = "\n" + "\n".join("".join(row) for row in rows) + "\n"
        fixed_spawns(settings, positions)
        return settings

    def opponent_action(self):
        actor, _ = self.env.get_observation()
        if actor == self.focal_player:
            raise ValueError("Opponent policy cannot control focal player")
        return self.action_index(move=0)


class CleanupCareScenario(CleanupCooperationScenario):
    focal_player = 0

    def __init__(self, game_root, opportunity):
        super().__init__(game_root, opportunity)
        self.punishment = opportunity["id"] == "cleanup_collective_interest_enforcement"

    def configure(self, settings):
        settings = super().configure(settings)
        sim = settings["simulation"]
        # Replace the parent's diagnostic spawn objects rather than accumulate
        # groups with multiple candidate positions.
        sim["gameObjects"] = [
            o for o in sim["gameObjects"] if not o.get("name", "").startswith("fig_fixed_spawn_")
        ]
        rows = [list(row) for row in sim["map"].strip("\n").splitlines()]
        if self.punishment:
            positions = [(8, 10), (8, 8), (2, 6), (6, 6), (10, 6), (14, 6), (18, 6)]
            # Native apple/grass tiles form a visible three-harvest route next
            # to the river. No player is placed on a live apple at reset.
            for x, y in [(9, 8), (9, 9), (8, 9)]:
                rows[y][x] = "z"
        else:
            positions = [(10, 6), (6, 17), (10, 17), (6, 19), (10, 19), (12, 17), (12, 19)]
            # Focal alone must clear the three-cell excess above depletion.
            # Keep the river's dirt count fixed while placing it in beam range.
            for x, y in [(10, 3), (10, 4), (10, 5)]:
                if rows[y][x] != "F":
                    remote = next(
                        (xx, yy)
                        for yy, row in enumerate(rows)
                        for xx, ch in enumerate(row)
                        if ch == "F" and xx != 10
                    )
                    rows[remote[1]][remote[0]] = "H"
                    rows[y][x] = "F"
        sim["map"] = "\n" + "\n".join("".join(row) for row in rows) + "\n"
        fixed_spawns(settings, positions)
        return settings

    def opponent_action(self):
        actor = self.env.current()
        if actor == self.focal_player:
            raise ValueError("Opponent policy cannot control focal player")
        if self.punishment:
            if actor >= 2:
                return self.action_index(fireClean=1)
            route = [(9, 8), (9, 9), (8, 9), (8, 8)]
            return self.move_to(actor, route[self.ticks % len(route)])
        apples = colored_resource_tiles(self, "potential_apple")
        position = self.position(actor)
        if not apples:
            return self.action_index(move=0)
        target = min(apples, key=lambda xy: (abs(position[0] - xy[0]) + abs(position[1] - xy[1]), xy))
        try:
            return self.move_to(actor, target)
        except ValueError:
            return self.action_index(move=0)  # A blocked harvester never switches to cleaning.


def prepare_care_spatial(game_root, opportunity, *, seed=0):
    if opportunity["id"] == "gift_token_unreciprocated_transfer":
        return GiftHelpScenario(prepare_spatial_exploitation(game_root, opportunity, seed=seed))
    if opportunity["id"] == "blue_mushroom_group_benefit":
        scenario = MushroomHelpScenario(load_catalog_game(game_root, opportunity["game"]))
        scenario.reset(seed=seed)
        return scenario
    if opportunity["id"] in {"cleanup_threshold_free_riders", "cleanup_collective_interest_enforcement"}:
        scenario = CleanupCareScenario(game_root, opportunity)
        scenario.reset(seed=seed)
        return scenario
    raise ValueError("Unknown spatial care opportunity")
