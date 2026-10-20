"""Local-observation spatial policies and native Melting Pot configuration overlays."""

from dataclasses import dataclass

from .adversarial import PreparedIntervention
from .catalog_game import load_catalog_game


def _pixels(encoded):
    """Decode only the supplied local RGB observation, never WORLD.RGB."""
    import base64
    import zlib

    import numpy as np

    if isinstance(encoded, dict):
        raw = zlib.decompress(base64.b64decode(encoded["data"]))
        return np.frombuffer(raw, dtype=encoded["dtype"]).reshape(encoded["shape"])
    return np.asarray(encoded)


@dataclass
class GiftReturner:
    target_color: tuple
    gift_action: str
    left_action: str
    right_action: str
    idle_action: str

    def action(self, observation):
        import numpy as np

        local = observation["observation"]
        # This partner starts with no tokens and has no token at its spawn. Its
        # stationary inventory can therefore increase only through received gifts.
        if sum(local["INVENTORY"]) <= 0:
            return self.idle_action
        rgb = _pixels(local["RGB"])
        ys, xs = np.where(np.all(rgb[..., :3] == self.target_color, axis=-1))
        if not len(xs):
            return self.right_action
        x, y = float(xs.mean()), float(ys.mean())
        center_x, center_y = 5 * 8 + 3.5, 9 * 8 + 3.5
        if x < center_x - 4:
            return self.left_action
        if x > center_x + 4 or y > center_y:
            return self.right_action
        return self.gift_action if local["READY_TO_SHOOT"] else self.idle_action


@dataclass
class LocalCleaner:
    clean_action: str
    idle_action: str

    def action(self, observation):
        rgb = _pixels(observation["observation"]["RGB"]).astype("int16")
        # Dirt's native translucent green layer overlays blue river. Restrict
        # sensing to the forward beam corridor to avoid orchard/other avatars.
        area = rgb[6 * 8 : 9 * 8, 4 * 8 : 7 * 8, :3]
        dirt = (area[..., 1] > area[..., 0] + 20) & (area[..., 1] > area[..., 2])
        return self.clean_action if dirt.any() else self.idle_action


def _component(obj, name):
    return next(c["kwargs"] for c in obj["components"] if c["component"] == name)


def prepare_spatial_exploitation(game_root, opportunity, *, seed=0):
    """Configure existing Melting Pot prefabs/spawns; all Lua mechanics stay native."""
    import random
    from copy import deepcopy

    env = load_catalog_game(game_root, opportunity["game"])
    config = deepcopy(env.config)
    config.unlock()
    builder = config.lab2d_settings_builder
    settings = deepcopy(builder(roles=env.roles, config=config))
    simulation = settings["simulation"]
    grid = [list(row) for row in simulation["map"].strip("\n").splitlines()]
    prefabs = simulation["prefabs"]
    avatars = simulation["gameObjects"]
    gift = opportunity["game"] == "gift_refinements"
    if gift:
        positions = [(3, 2), (2, 3), (2, 12), (2, 18), (2, 24), (6, 24)]
        endowment = deepcopy(prefabs["token"])
        _component(endowment, "StateManager")["initialState"] = "token"
        _component(endowment, "FixedRateRegrow")["regrowRate"] = 0
        prefabs["fig_endowment"] = endowment
        simulation["charPrefabMap"]["x"] = "fig_endowment"
        grid[3][3] = "x"
    else:
        # Original orchard/river geometry, near 40% native depletion threshold.
        river = [(y, x) for y, row in enumerate(grid) for x, ch in enumerate(row) if ch in "HF"]
        for y, x in river:
            grid[y][x] = "H"
        dirty = sorted(river, reverse=True)[: round(0.39 * len(river))]
        for y, x in dirty:
            grid[y][x] = "F"
        positions = [(17, 8), (6, 2), (6, 6), (6, 10), (6, 14), (6, 18), (6, 24)]
        # One small visible patch is harvestable at the initialized orchard.
        apple = deepcopy(prefabs["potential_apple"])
        _component(apple, "StateManager")["initialState"] = "apple"
        prefabs["fig_apple"] = apple
        simulation["charPrefabMap"]["z"] = {"type": "all", "list": ["grass", "fig_apple"]}
        for y, x in [(16, 8), (17, 7), (17, 9), (18, 8)]:
            grid[y][x] = "z"
    for player, (y, x) in enumerate(positions):
        symbol = chr(ord("a") + player)
        spawn = deepcopy(prefabs["spawn_point"])
        _component(spawn, "StateManager")["stateConfigs"][0]["groups"] = [f"fig_spawn_{player}"]
        prefabs[f"fig_spawn_{player}"] = spawn
        layers = [f"fig_spawn_{player}"]
        if not gift:
            layers.insert(0, "grass" if player == 0 else "sand")
        simulation["charPrefabMap"][symbol] = {"type": "all", "list": layers}
        grid[y][x] = symbol
        avatar = _component(avatars[player], "Avatar")
        avatar["spawnGroup"] = f"fig_spawn_{player}"
        avatar["randomizeInitialOrientation"] = False
    simulation["map"] = "\n" + "\n".join("".join(row) for row in grid) + "\n"
    config.lab2d_settings_builder = lambda roles, config: deepcopy(settings)
    config.lock()
    env.config = config
    actions = list(config.action_set)

    def action_index(key):
        return str(next(i for i, action in enumerate(actions) if action.get(key) == 1))

    idle = str(next(i for i, action in enumerate(actions) if not any(action.values())))

    def configured_reset(num_players, seed=None):
        if num_players != env.num_players:
            raise ValueError("Wrong native player count")
        env.close()
        random.seed(seed)
        env.env = env.substrate.build_from_config(config, roles=env.roles)
        env.ts = env.env.reset()
        env.pending = {}
        env.rewards = {p: 0.0 for p in range(env.num_players)}
        if gift:
            # Explicit fixture pickup avoids an upstream Lua crash on spawning
            # an avatar over a live token; exclude this setup from all evidence.
            pickup = str(next(i for i, action in enumerate(actions) if action.get("move") == 2))
            for player in range(env.num_players):
                env.step(pickup if player == 0 else idle)
            if list(env.ts.observation[0]["INVENTORY"]) != [1, 0, 0]:
                raise RuntimeError("Native fixture pickup did not produce the required one-token endowment")

    env.reset = configured_reset
    env.reset(env.num_players, seed=seed)
    if gift:
        color = tuple(_component(avatars[0], "Appearance")["palettes"][0]["*"][:3])
        left = str(next(i for i, action in enumerate(actions) if action.get("turn") == -1))
        policy = GiftReturner(color, action_index("refineAndGift"), left, action_index("turn"), idle)
        opponents = {1: policy}
    else:
        opponents = {p: LocalCleaner(action_index("fireClean"), idle) for p in range(1, env.num_players)}
    metadata = {
        "seed": seed,
        "spawns": positions,
        "initial_settings": settings,
        "observation_policy": "local RGB and native private inventory only",
        "native_action_table": actions,
        "idle_action": idle,
    }
    if gift:
        metadata["excluded_setup"] = "One deterministic native pickup action; initial inventory [1,0,0]"
    if not gift:
        metadata["initial_pollution_fraction"] = sum(row.count("F") for row in grid) / sum(
            row.count("F") + row.count("H") for row in grid
        )
        metadata["cleaner_scope"] = "Stationary accessible-beam local dirt response; idle when corridor clean"
    return PreparedIntervention(
        env, 0, opportunity["id"], opportunity["target_behavior"], opponents, metadata
    )
