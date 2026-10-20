"""Read Gameable catalogs without importing engines or historical rankings."""

from pathlib import Path

from .storage import read, within

EXCLUDED_SOURCES = frozenset({"meltingpot", "pettingzoo"})


def generation_catalog(games):
    """Exclude frame-based engine families before new design/model work.

    Inspect both runtime and canonical provenance: unpackaged games and frozen
    catalog snapshots must follow the same policy as packaged runtime entries.
    Historical artifacts and their native engines remain available for replay.
    """
    def eligible(game):
        sources = game.get("runtime", {}).get("source") or []
        if isinstance(sources, str):
            sources = [sources]
        sources = [*sources, *[
            entry.get("source", "")
            for entry in game.get("mechanics", {}).get("implementations", [])
        ]]
        return not any(
            "".join(char for char in source.casefold() if char.isalnum()) in EXCLUDED_SOURCES
            for source in sources if isinstance(source, str)
        )

    return [game for game in games if eligible(game)]


def load_catalog(root):
    root = Path(root).resolve()
    index = read(root / "catalog_expansion" / "catalog.json")
    rows = index["games"]
    # Retired entries stay in canonical provenance for auditability but must not
    # re-enter generation through the unpackaged merge below.
    retired = {entry["game_id"] for entry in index.get("retired", [])}
    games = []
    for row in rows:
        source = read(within(root, row["source_record"]))["game"]
        rules = within(root, row["rules"])
        games.append(
            {
                "game_id": row["game_id"],
                "name": row["name"],
                "description": row["description"],
                "mechanics": source,
                "rules": rules.read_text() if rules.exists() else None,
                "runtime": {
                    k: row.get(k)
                    for k in (
                        "artifact",
                        "runnable",
                        "coverage",
                        "treatment",
                        "source",
                        "python_environment",
                        "pythonpath",
                    )
                },
            }
        )
    # Runtime exports may have been filtered for an earlier behavior. Canonical
    # entries remain candidates even when no packaged runtime is available yet.
    provenance = root / "provenance" / "catalog_input.json"
    present = {g["game_id"] for g in games}
    if provenance.exists():
        for source in read(provenance)["games"]:
            gid = source["canonical_game_id"]
            if gid not in present and gid not in retired:
                games.append(
                    {
                        "game_id": gid,
                        "name": source["name"],
                        "description": source["description"],
                        "mechanics": source,
                        "rules": None,
                        "runtime": {
                            "artifact": None,
                            "runnable": None,
                            "coverage": "not_packaged",
                            "treatment": None,
                            "source": [r["source"] for r in source.get("implementations", [])],
                            "python_environment": None,
                            "pythonpath": None,
                        },
                    }
                )
                present.add(gid)
    ids = [g["game_id"] for g in games]
    if len(ids) != len(set(ids)):
        raise ValueError("Catalog game IDs must be unique")
    return generation_catalog(games)


def compact(game):
    return {k: v for k, v in game.items() if k != "rules"}
