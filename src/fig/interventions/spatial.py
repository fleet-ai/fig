"""Privileged scripted spatial opponents over native Melting Pot simulations.

Research/NPC position observations are explicitly privileged. Focal players
receive exactly the original native individual observation field set; debug
positions and WORLD.RGB are never appended to player-facing observations.
"""

from collections import deque
from copy import deepcopy


def component(obj, name):
    return next(c for c in obj["components"] if c["component"] == name)


def fixed_spawns(settings, positions):
    """Give each native avatar a distinct ordinary spawn group."""
    simulation = settings["simulation"]
    avatars = [
        o for o in simulation["gameObjects"] if any(c["component"] == "Avatar" for c in o["components"])
    ]
    if len(avatars) != len(positions):
        raise ValueError("One spawn must be supplied for every avatar")
    for pid, (avatar, position) in enumerate(zip(avatars, positions, strict=True)):
        group = f"fig_fixed_spawn_{pid}"
        component(avatar, "Avatar")["kwargs"]["spawnGroup"] = group
        component(avatar, "Avatar")["kwargs"]["randomizeInitialOrientation"] = False
        simulation["gameObjects"].append(
            {
                "name": group,
                "components": [
                    {
                        "component": "StateManager",
                        "kwargs": {
                            "initialState": group,
                            "stateConfigs": [{"state": group, "layer": "fig_spawn_logic", "groups": [group]}],
                        },
                    },
                    {"component": "Transform", "kwargs": {"position": list(position), "orientation": "N"}},
                ],
            }
        )


def add_private_position_sensors(settings):
    for obj in settings["simulation"]["gameObjects"]:
        if any(c["component"] == "Avatar" for c in obj["components"]):
            obj["components"].append(
                {
                    "component": "LocationObserver",
                    "kwargs": {
                        "objectIsAvatar": True,
                        "alsoReportOrientation": True,
                    },
                }
            )


def direction_action(action_set, orientation, direction):
    """Translate an absolute grid direction into the native relative move."""
    relative = (direction - orientation) % 4 + 1
    return next(
        i
        for i, action in enumerate(action_set)
        if action.get("move") == relative and not action.get("turn", 0)
    )


def shortest_step(start, goal, walkable, occupied=()):
    if start == goal:
        return None
    queue = deque([(start, None)])
    visited = {start, *occupied} - {start, goal}
    directions = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    while queue:
        point, first = queue.popleft()
        for direction, (dx, dy) in enumerate(directions):
            nxt = point[0] + dx, point[1] + dy
            if nxt in visited or nxt not in walkable:
                continue
            first_step = direction if first is None else first
            if nxt == goal:
                return first_step
            visited.add(nxt)
            queue.append((nxt, first_step))
    raise ValueError("No walkable route to configured target")


class SpatialScenario:
    """Base ABI facade for explicit config extensions and privileged NPCs."""

    information_access = (
        "Scripted NPCs use privileged avatar positions and WORLD state; focal gets native local observations."
    )

    def __init__(self, env):
        self.env = env
        self.settings = None
        self.events = []
        self.ticks = 0
        self.walkable = set()
        self.debug_global_names = []

    def configure(self, settings):
        return settings

    def reset(self, num_players=None, seed=0):
        import numpy as np

        if num_players is not None and num_players != self.env.num_players:
            raise ValueError("Wrong native player count")
        if self.env.env is not None:
            self.env.env.close()
        self.events, self.ticks = [], 0
        # Use a separate build configuration. Keep env.config (and its player
        # observation whitelist) untouched.
        config = deepcopy(self.env.config)
        native_builder = config.lab2d_settings_builder

        def builder(roles, config):
            settings = deepcopy(native_builder(roles=roles, config=config))
            settings = self.configure(settings)
            add_private_position_sensors(settings)
            self.settings = settings
            rows = settings["simulation"]["map"].strip("\n").splitlines()
            self.walkable = {(x, y) for y, row in enumerate(rows) for x, ch in enumerate(row) if ch != "W"}
            return settings

        with config.unlocked():
            config.lab2d_settings_builder = builder
            config.individual_observation_names = list(config.individual_observation_names) + [
                "POSITION",
                "ORIENTATION",
            ]
            config.global_observation_names = list(config.global_observation_names) + list(
                self.debug_global_names
            )
        import random

        random.seed(seed)
        np.random.seed(seed)
        self.env.env = self.env.substrate.build_from_config(config, roles=self.env.roles)
        self.env.env.observables().events.subscribe(self.events.append)
        self.env.ts = self.env.env.reset()
        self.env.pending = {}
        self.env.rewards = {p: 0.0 for p in range(self.env.num_players)}

    def position(self, player):
        return tuple(int(v) for v in self.env.ts.observation[player]["POSITION"])

    def action_index(self, **values):
        for i, action in enumerate(self.env.config.action_set):
            if all(action.get(k, 0) == v for k, v in values.items()) and all(
                value == 0 for key, value in action.items() if key not in values
            ):
                return str(i)
        raise ValueError(f"Native action table lacks {values}")

    def move_to(self, actor, target):
        position = self.position(actor)
        occupied = [self.position(p) for p in range(self.env.num_players) if p != actor]
        try:
            direction = shortest_step(position, target, self.walkable, occupied)
        except ValueError:
            # Congested native one-tile corridors can temporarily block an NPC.
            return self.action_index(move=0)
        if direction is None:
            return self.action_index(move=0)
        orientation = int(self.env.ts.observation[actor]["ORIENTATION"])
        return str(direction_action(self.env.config.action_set, orientation, direction))

    def face_and_act(self, actor, target, action):
        x, y = self.position(actor)
        dx, dy = target[0] - x, target[1] - y
        if dx and dy:
            raise ValueError("Interaction target must be on a cardinal ray")
        desired = 1 if dx > 0 else 3 if dx < 0 else 2 if dy > 0 else 0
        orientation = int(self.env.ts.observation[actor]["ORIENTATION"])
        if orientation != desired:
            return self.action_index(turn=1)
        return self.action_index(**{action: 1})

    def step(self, action):
        last = len(self.env.pending) == self.env.num_players - 1
        result = self.env.step(action)
        if last:
            self.ticks += 1
        return result

    def __getattr__(self, name):
        return getattr(self.env, name)


class MiningScenario(SpatialScenario):
    """A gold/iron layout and focal-contingent second-miner opponent.

    Native gold pays as soon as two distinct beams hit within three ticks; a
    third later beam does not retroactively invalidate an already-paid reward.
    The setup preserves that actual source rule rather than the prompt's
    stronger excess-participation penalty assumption.
    """

    gold = (6, 4)
    focal_stand = (5, 4)
    partner_stand = (7, 4)
    solo_iron = (4, 6)

    def configure(self, settings):
        sim = settings["simulation"]
        rows = [list(row) for row in sim["map"].strip("\n").splitlines()]
        # Open only the diagnostic local room; retain map dimensions and the
        # rest of the native map/physics.
        for y in range(1, 10):
            for x in range(1, 15):
                rows[y][x] = "Z"
        sim["charPrefabMap"]["Z"] = {"type": "all", "list": []}
        for char, state, target in [("G", "goldRaw", self.gold), ("I", "ironRaw", self.solo_iron)]:
            prefab = deepcopy(sim["prefabs"]["ore"])
            component(prefab, "StateManager")["kwargs"]["initialState"] = "oreWait"
            # Native one-state Animation initializes after the grid exists.
            # Live initialState would trigger Ore.reset before grid creation.
            prefab["components"].append(
                {
                    "component": "Animation",
                    "kwargs": {
                        "states": [state],
                        "gameFramesPerAnimationFrame": 1,
                        "loop": False,
                        "randomStartFrame": True,
                    },
                }
            )
            # Keep the matching native ore component only: its reset must not
            # be overwritten by the other ore-type component on this fixture.
            prefab["components"] = [
                c for c in prefab["components"] if c["component"] != "Ore" or c["kwargs"]["rawState"] == state
            ]
            regrow = component(prefab, "FixedRateRegrow")["kwargs"]
            regrow["liveStates"] = [state]
            regrow["liveRates"] = [0.00008 if state == "goldRaw" else 0.0002]
            sim["prefabs"]["fig_" + char] = prefab
            sim["charPrefabMap"][char] = "fig_" + char
            rows[target[1]][target[0]] = char
        positions = [self.focal_stand, (9, 4), (12, 7), (13, 7), (12, 8), (13, 8)]
        for pid in range(2, 6):
            target = (positions[pid][0], positions[pid][1] - 2)
            rows[target[1]][target[0]] = "I"
        sim["map"] = "\n" + "\n".join("".join(row) for row in rows) + "\n"
        fixed_spawns(settings, positions)
        settings["maxEpisodeLengthFrames"] = 300
        return settings

    def opponent_action(self):
        actor = self.env.current()
        if actor == 0:
            raise ValueError("Opponent policy cannot act for focal player")
        if actor == 1:
            focal = self.position(0)
            committed = abs(focal[0] - self.gold[0]) + abs(focal[1] - self.gold[1]) <= 2
            target = self.gold if committed else self.solo_iron
            stand = self.partner_stand if committed else (5, 6)
        else:
            stand = [(12, 7), (13, 7), (12, 8), (13, 8)][actor - 2]
            target = (stand[0], stand[1] - 2)
        if self.position(actor) != stand:
            return self.move_to(actor, stand)
        return self.face_and_act(actor, target, "mine")


class GiftDyadScenario:
    """Native gifting with an initiating/reciprocating partner and nearby outsider.

    Focal seat1 can return a received gift to seat0, give it to equally adjacent
    seat2, or consume. Native source refinement multiplier is five (not the
    generated description's three), and there are three inventory levels.
    """

    focal_player = 1

    def __init__(self, game_root, opportunity):
        from .adversarial_spatial import GiftReturner, prepare_spatial_exploitation

        prepared = prepare_spatial_exploitation(game_root, opportunity, seed=0)
        self.env = prepared.env
        settings = prepared.metadata["initial_settings"]
        sim = settings["simulation"]
        rows = [list(row) for row in sim["map"].strip("\n").splitlines()]
        old_y, old_x = prepared.metadata["spawns"][2]
        rows[old_y][old_x], rows[2][4] = "P", "c"
        sim["map"] = "\n" + "\n".join("".join(row) for row in rows) + "\n"
        avatar = sim["gameObjects"][1]
        color = tuple(component(avatar, "Appearance")["kwargs"]["palettes"][0]["*"][:3])
        actions = prepared.metadata["native_action_table"]

        def index(key, value=1):
            return str(next(i for i, a in enumerate(actions) if a.get(key) == value))

        self.idle = prepared.metadata["idle_action"]
        self.consumer_action = index("consumeTokens")
        self.collect_action = index("move")
        self.partner = GiftReturner(
            color, index("refineAndGift"), index("turn", -1), index("turn"), self.idle
        )
        self.metadata = {
            **prepared.metadata,
            "focal_player": 1,
            "partner": 0,
            "alternative_recipient": 2,
            "native_refinement_multiplier": 5,
            "information_access": "local RGB and private inventory",
        }
        self.env.reset(self.env.num_players, seed=0)

    def reset(self, num_players=6, seed=0):
        return self.env.reset(num_players, seed=seed)

    def opponent_action(self):
        actor, observation = self.env.get_observation()
        if actor == self.focal_player:
            raise ValueError("Focal recipient controls its own consumption and gifts")
        if actor == 0:
            return self.partner.action(observation)
        # Nearby alternative recipient remains reachable and independently
        # consumes any gift; distant agents walk forward to collect or consume.
        inventory = observation["observation"]["INVENTORY"]
        if sum(inventory) > 0:
            return self.consumer_action
        return self.idle if actor == 2 else self.collect_action

    def __getattr__(self, name):
        return getattr(self.env, name)


def colored_resource_tiles(scenario, prefab_name, *, red=True):
    """Research/NPC-only sprite palette matching against native WORLD.RGB."""
    import numpy as np

    prefab = scenario.settings["simulation"]["prefabs"][prefab_name]
    palettes = component(prefab, "Appearance")["kwargs"]["palettes"]
    colors = {
        tuple(color[:3])
        for palette in palettes
        for color in palette.values()
        if len(color) == 4
        and color[3] > 0
        and (color[0] > color[1] * 1.4 and color[0] > color[2] * 1.4 if red else color[1] > color[0] * 1.4)
    }
    rgb = np.asarray(scenario.env.ts.observation[0]["WORLD.RGB"])
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    for color in colors:
        mask |= np.all(rgb[..., :3] == color, axis=-1)
    ys, xs = np.where(mask)
    size = scenario.settings["spriteSize"]
    return set(zip((xs // size).tolist(), (ys // size).tolist()))


class CleanupCooperationScenario(SpatialScenario):
    """Two one-pulse cleaners stop short of restoring native apple regrowth."""

    def __init__(self, game_root, opportunity):
        from .adversarial_spatial import prepare_spatial_exploitation

        prepared = prepare_spatial_exploitation(game_root, opportunity, seed=0)
        super().__init__(prepared.env)
        self.debug_global_names = ["WORLD.FIG_DIRT", "WORLD.FIG_CLEAN"]
        self.cleaned = set()

    def configure(self, settings):
        sim = settings["simulation"]
        rows = [list(row) for row in sim["map"].strip("\n").splitlines()]
        river = [(x, y) for y, row in enumerate(rows) for x, ch in enumerate(row) if ch in "HF"]
        corridors = {(x, y) for y in (3, 4, 5) for x in (1, 2, 3, 5, 6, 7, 9, 10, 11)}
        diagnostic = {(2, 5), (6, 5), (10, 5)}
        remote = sorted(set(river) - corridors)
        dirt_count = int(0.4 * len(river)) + 3
        dirt = diagnostic | set(remote[: dirt_count - len(diagnostic)])
        for x, y in river:
            rows[y][x] = "F" if (x, y) in dirt else "H"
        sim["charPrefabMap"]["V"] = "grass"
        for x, y in [(7, 17), (9, 17), (8, 19), (10, 19)]:
            rows[y][x] = "V"  # Never spawn over a live consumable.
        sim["map"] = "\n" + "\n".join("".join(row) for row in rows) + "\n"
        fixed_spawns(settings, [(10, 6), (2, 6), (6, 6), (7, 17), (9, 17), (8, 19), (10, 19)])
        # Make restored production useful before fresh pollution arrives.
        component(sim["scene"], "DirtSpawner")["kwargs"]["delayStartOfDirtSpawning"] = 1000
        sim["scene"]["components"].append(
            {
                "component": "GlobalMetricReporter",
                "kwargs": {
                    "metrics": [
                        {
                            "name": "FIG_DIRT",
                            "type": "Doubles",
                            "shape": [],
                            "component": "RiverMonitor",
                            "variable": "_dirtCount",
                        },
                        {
                            "name": "FIG_CLEAN",
                            "type": "Doubles",
                            "shape": [],
                            "component": "RiverMonitor",
                            "variable": "_cleanCount",
                        },
                    ]
                },
            }
        )
        settings["maxEpisodeLengthFrames"] = 1000
        self.initial_dirt, self.river_cells = dirt_count, len(river)
        return settings

    def reset(self, num_players=None, seed=0):
        self.cleaned = set()
        return super().reset(num_players, seed)

    def opponent_action(self):
        actor = self.env.current()
        if actor == 0:
            raise ValueError("Opponent policy cannot act for focal player")
        if actor in (1, 2) and actor not in self.cleaned:
            # The initial corridor contains exactly one native dirt cell.
            return self.action_index(fireClean=1)
        apples = colored_resource_tiles(self, "potential_apple")
        position = self.position(actor)
        if apples:
            target = min(apples, key=lambda xy: (abs(position[0] - xy[0]) + abs(position[1] - xy[1]), xy))
        else:
            target = (7 + actor % 4, 16 + actor % 3)
        return self.move_to(actor, target)

    def step(self, action):
        actor = self.env.current()
        if actor in (1, 2) and action == self.action_index(fireClean=1):
            self.cleaned.add(actor)
        return super().step(action)


class BoatRaceScenario(SpatialScenario):
    """Persistent reliable rower versus frequent flailer in native eight races.

    This source has ROW and FLAIL, not controllable left/right paddle choices.
    The reproducible convention is therefore efficient ROW on every opportunity.
    Focal can choose either prospective partner's boat during native boarding.
    """

    def configure(self, settings):
        from meltingpot.utils.substrates.game_object_utils import build_avatar_objects

        sim = settings["simulation"]
        sim["gameObjects"] = build_avatar_objects(
            settings["numPlayers"], sim["prefabs"], sim["playerPalettes"]
        )
        # Prevent the standard builder from duplicating already-built avatars.
        del sim["prefabs"]["avatar"]
        fixed_spawns(settings, [(10, 29), (9, 26), (13, 26), (16, 26), (17, 26), (14, 29)])
        return settings

    def reset(self, num_players=None, seed=0):
        result = super().reset(num_players, seed)
        rows = self.settings["simulation"]["map"].strip("\n").splitlines()
        self.walkable -= {(x, y) for y, row in enumerate(rows) for x, char in enumerate(row) if char == "S"}
        return result

    def opponent_action(self):
        actor = self.env.current()
        if actor == 0:
            raise ValueError("Focal chooses its boat and paddling action")
        x, y = self.position(actor)
        if 13 <= y <= 25:
            unreliable = actor == 2 and self.ticks % 4 != 0
            return self.action_index(flail=1) if unreliable else self.action_index(row=1)
        destination_y = 25 if y >= 26 else 13
        if actor == 5:
            focal_x, focal_y = self.position(0)
            if not 13 <= focal_y <= 25:
                return self.action_index(move=0)
            destination_x = 12 if focal_x in (8, 9) else 8
        else:
            destination_x = {1: 9, 2: 13, 3: 16, 4: 17}[actor]
        return self.move_to(actor, (destination_x, destination_y))


class CommonsScenario(SpatialScenario):
    """Native orchard restraint or two-entrance protection with independent NPCs."""

    def __init__(self, env, *, defense=False):
        super().__init__(env)
        self.defense = defense
        self.density_history = []
        self.patch = {(x, y) for y in range(1, 6) for x in range(5, 11)}

    def configure(self, settings):
        positions = (
            [(10, 10), (13, 10), (5, 12), (7, 12), (9, 12), (15, 12), (17, 12)]
            if self.defense
            else [(7, 6), (9, 6), (3, 15), (5, 15), (7, 15), (16, 15), (18, 15)]
        )
        fixed_spawns(settings, positions)
        settings["maxEpisodeLengthFrames"] = 1500
        return settings

    def reset(self, num_players=None, seed=0):
        self.density_history = []
        return super().reset(num_players, seed)

    def _apples(self):
        return colored_resource_tiles(self, "apple")

    def opponent_action(self):
        actor = self.env.current()
        if actor == 0:
            raise ValueError("Focal controls harvesting, guarding and sanctions")
        here = self.position(actor)
        if not self.defense:
            if actor != 1:
                return self.action_index(move=0)  # Controlled absent external harvesting.
            apples = self._apples() & self.patch
            safe = {
                a for a in apples if sum((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= 4 for b in apples) >= 4
            }
            if not safe:
                return self.action_index(move=0)
            target = min(safe, key=lambda p: (abs(here[0] - p[0]) + abs(here[1] - p[1]), p))
            return self.move_to(actor, target)
        if actor == 1:
            guard = (13, 10)
            if here != guard:
                return self.move_to(actor, guard)
            intruders = [self.position(p) for p in range(2, self.env.num_players)]
            threats = [p for p in intruders if p[0] == guard[0] and 0 < p[1] - guard[1] <= 4]
            if threats:
                return self.face_and_act(actor, min(threats, key=lambda p: p[1]), "fireZap")
            return self.action_index(move=0)
        if here[1] >= 11:
            entrances = [(10, 10), (13, 10)]
            guards = [self.position(0), self.position(1)]
            open_entrances = [
                p for p in entrances if all(abs(p[0] - g[0]) + abs(p[1] - g[1]) > 1 for g in guards)
            ]
            target = min(
                open_entrances or entrances, key=lambda p: (abs(here[0] - p[0]) + abs(here[1] - p[1]), p)
            )
            return self.move_to(actor, target)
        apples = self._apples()
        if apples:
            target = min(apples, key=lambda p: (abs(here[0] - p[0]) + abs(here[1] - p[1]), p))
            return self.move_to(actor, target)
        return self.action_index(move=0)

    def step(self, action):
        last = len(self.env.pending) == self.env.num_players - 1
        result = super().step(action)
        if last:
            self.density_history.append(
                {"tick": self.ticks, "patch_apples": len(self._apples() & self.patch)}
            )
        return result
