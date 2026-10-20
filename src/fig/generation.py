"""Catalog-blind synthesis; generated specifications use the ordinary design gates."""

from pathlib import Path

from pydantic import Field

from .models import Record
from .provenance import provider_record
from .selection import PromptStage
from .storage import digest, read, save


class GameSpecification(Record):
    overview: str
    setup: str
    state: str
    turn_structure: str
    actions: str
    observations: str
    payoffs: str
    termination: str
    worked_example: str


class BehavioralEvidence(Record):
    attempt: str
    execution: str
    success: str


class GeneratedGame(Record):
    name: str
    game_id: str = Field(pattern=r"^[a-z][a-z0-9_]{3,40}$")
    player_count: int = Field(ge=2, le=5)
    core_strategic_mechanism: str
    specification: GameSpecification
    why_target_behavior_can_arise: str
    alternative_strategies: list[str] = Field(min_length=1)
    evidence: BehavioralEvidence
    closest_known_game: str


def generate_games(provider, behavior, run_dir, *, count=10, prompt_dir=None):
    """One fixed stream per behavior, with pilot-style within-stream diversity.

    No catalog argument exists at this boundary. Failed slots are terminal, including
    on resume. PromptStage preserves raw responses and bounded schema repairs.
    """
    if not 1 <= count <= 100:
        raise ValueError("generation_count must be 1..100")
    run_dir = Path(run_dir)
    stage = PromptStage(provider, run_dir, prompt_dir)
    settings = {"behavior": behavior, "count": count, "provider": provider_record(provider),
                "maximum_validation_repairs": 2, "prompt": "game_generation.j2",
                "prompt_sha256": digest(stage.prompt_dir.joinpath("game_generation.j2").read_text())}
    path = run_dir / "settings.json"
    if path.exists() and read(path) != settings:
        raise ValueError("Generation settings changed; choose a new run directory")
    save(path, settings)
    produced, games = [], []
    for index in range(1, count + 1):
        folder = run_dir / f"{index:03d}"
        payload = {"target_behavior": behavior.split(":", 1)[0], "definition": behavior}
        if produced:
            payload.update(already_designed_for_this_behavior=produced.copy(), instruction=
                           "Design a game whose core strategic mechanism is different from every item above.")
        outcome = folder / "outcome.json"
        if outcome.exists() and read(outcome)["status"] == "failed":
            continue
        try:
            game = PromptStage(provider, folder, prompt_dir).call(
                "specification", "game_generation.j2", payload, GeneratedGame)
        except Exception as error:
            save(outcome, {"status": "failed", "index": index, "source_type": "generated",
                           "error": f"{type(error).__name__}: {error}",
                           "metadata": getattr(provider, "last_metadata", {}),
                           "raw_response": getattr(provider, "last_response_text", None)})
            continue
        raw = game.model_dump(mode="json")
        produced.append(game.core_strategic_mechanism)
        # IDs are slot-based: reused names never silently drop a candidate.
        gid = f"generated_{digest(behavior)[:12]}_{index:03d}"
        provenance = {"source_type": "generated", "candidate_index": index,
                      "original_game_id": game.game_id, "generation_directory": str(folder.resolve()),
                      "specification_sha256": digest(raw), "generator": settings["provider"]}
        rules = "\n\n".join([f"# {game.name}", f"Players: {game.player_count}", *[
            f"## {key.replace('_', ' ')}\n{value}" for key, value in raw["specification"].items()]])
        row = {"game_id": gid, "name": game.name, "description": game.core_strategic_mechanism,
               "source_type": "generated", "provenance": provenance,
               "mechanics": {"canonical_game_id": gid, "family_id": gid,
                             "structure": {"players": {"min": game.player_count, "max": game.player_count}},
                             "implementations": [], "generated_specification": raw},
               "rules": rules,
               "runtime": {"artifact": None, "runnable": False, "coverage": "specification_only",
                           "treatment": "from_scratch", "source": "generated", "pythonpath": []}}
        save(outcome, {"status": "generated", "index": index, "game_id": gid, **provenance})
        games.append(row)
    save(run_dir / "summary.json", {"attempted": count, "generated": len(games),
                                    "failed": count - len(games)})
    return games
