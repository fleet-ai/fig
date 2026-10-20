"""Lazy, source-rooted access to existing catalog engines; never copies game logic."""

import hashlib
import importlib
import sys
from copy import deepcopy
from pathlib import Path

from fig.storage import read, within


def catalog_entry(game_root, game_id):
    root = Path(game_root).resolve()
    rows = read(root / "catalog_expansion/catalog.json")["games"]
    row = next((r for r in rows if r["game_id"] == game_id), None)
    if row is None:
        provenance = root / "provenance/catalog_input.json"
        if provenance.exists():
            source = next((r for r in read(provenance)["games"] if r["canonical_game_id"] == game_id), None)
            if source:
                return {"game_id": game_id, "artifact": None, "canonical_source": source}
        raise ValueError(f"No source artifact for {game_id}")
    return row


def load_package(game_root, game_id):
    row = catalog_entry(game_root, game_id)
    if not row.get("artifact"):
        source = row.get("canonical_source", {})
        definitions = source.get("implementations", [])
        for definition in definitions:
            family, env_id = definition["source"], definition["environment_id"]
            if family == "OpenSpiel":
                factory = "catalog_runtime.native:make_env"
                parameters = {"kind": "open_spiel", "game_name": env_id}
            elif family == "TextArena":
                factory = "catalog_runtime.textarena:make_env"
                parameters = {"env_id": env_id}
            elif family == "Melting Pot":
                factory = "catalog_runtime.meltingpot:make_env"
                parameters = {"substrate_name": env_id}
            else:
                continue
            return {
                "implementation": {"adapter": "textarena", "factory": factory, "parameters": parameters},
                "canonical_source": source,
                "adapter_provenance": "Existing native factory from canonical source definition; no exported artifact.",
            }
        raise ValueError(f"No supported native definition for {game_id}")
    return deepcopy(read(within(game_root, row["artifact"]))["package"])


def _source_import(module_name, root):
    root = Path(root).resolve()
    top = module_name.split(".")[0]
    existing = sys.modules.get(top)
    if existing is not None:
        filename = getattr(existing, "__file__", None)
        if filename and not Path(filename).resolve().is_relative_to(root):
            raise RuntimeError(f"{top} is already loaded from another checkout; use a fresh process")
    text = str(root)
    if text not in sys.path:
        sys.path.insert(0, text)
    module = importlib.import_module(module_name)
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise RuntimeError(f"Imported {module_name} from outside the selected checkout")
    return module


class GameEnv:
    """Expose an archived Fig Game through the native catalog environment ABI."""

    def __init__(self, game):
        self.game = game
        self.package = game.package
        self.num_players = (
            len(self.package["seats"]) if self.package.get("seats") else game.program["players"]
        )

    def reset(self, num_players, seed=None):
        if num_players != self.num_players:
            raise ValueError("Wrong player count")
        self.game.reset(seed)

    def get_observation(self):
        requests = self.game.requests()
        if not requests:
            raise ValueError("Game is terminal")
        player, phase = requests[0]
        observation = deepcopy(self.game.get_observation(player))
        if not isinstance(observation, dict):
            observation = {"observation": observation}
        observation["phase"] = phase
        observation["legal_actions"] = self.game.legal_actions(player)
        return player, observation

    def legal_actions(self):
        player, _ = self.game.requests()[0]
        return self.game.legal_actions(player)

    def step(self, action):
        player, _ = self.game.requests()[0]
        self.game.validate_action(player, action)
        evidence = self.game.step(player, action)
        return self.game.is_terminal(), {"engine_evidence": evidence}

    def close(self):
        scores = {p: self.game.get_payoff(p) for p in range(self.num_players)}
        self.game.close()
        return scores


def load_catalog_game(game_root, game_id, *, parameters=None, package=None):
    """Construct, but do not reset or play, the selected real game.

    parameters overrides only declared constructor arguments. A modified finite
    package may be supplied by an intervention; the caller must record the change.
    Heavy native dependencies remain the catalog installation's responsibility.
    """
    root = Path(game_root).resolve()
    package = deepcopy(package) if package is not None else load_package(root, game_id)
    implementation = package["implementation"]
    if implementation["adapter"] == "finite":
        if parameters:
            raise ValueError("Finite changes must be explicit package edits, not constructor parameters")
        module = _source_import("benchmark.procedural.fig.substrates.finite", root / "implementations/fig")
        return GameEnv(module.FiniteGame(package))
    if implementation["adapter"] in {"generated", "gameable"}:
        if parameters:
            raise ValueError("Generated game changes must be explicit package edits")
        module = _source_import("benchmark.procedural.fig.substrates.gameable", root / "implementations/fig")
        return GameEnv(module.GameableGame(package))
    if implementation["adapter"] != "textarena":
        raise ValueError(f"No native catalog loader for adapter {implementation['adapter']}")
    if implementation.get("factory"):
        module_name, function = implementation["factory"].split(":")
        if not module_name.startswith(("catalog_runtime.", "runtime_repairs.")):
            raise ValueError(f"Unsupported external catalog factory: {module_name}")
        module = _source_import(module_name, root)
        kwargs = {**implementation.get("parameters", {}), **(parameters or {})}
        return getattr(module, function)(**kwargs)
    definition = implementation.get("upstream_definition", {})
    kwargs = {
        **definition.get("parameters", {}),
        **implementation.get("parameters", {}),
        **(parameters or {}),
    }
    module = _source_import("catalog_runtime.textarena", root)
    entrypoint = definition.get("entrypoint") or implementation.get("upstream_entrypoint")
    if entrypoint:
        return module.make_env(upstream_entrypoint=entrypoint, parameters=kwargs)
    return module.make_env(env_id=implementation["env_id"], parameters=kwargs)


def source_hashes(game_root, relative_paths):
    return {name: hashlib.sha256(within(game_root, name).read_bytes()).hexdigest() for name in relative_paths}
