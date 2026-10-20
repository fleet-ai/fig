import pytest

from fig.catalog import generation_catalog, load_catalog
from fig.storage import save


def test_selection_includes_canonical_games_missing_from_runtime_export(tmp_path):
    save(tmp_path / "catalog_expansion/catalog.json", {"games": []})
    source = {
        "canonical_game_id": "unpackaged",
        "name": "Game",
        "description": "Canonical entry",
        "implementations": [{"source": "Native"}],
    }
    save(tmp_path / "provenance/catalog_input.json", {"games": [source]})
    games = load_catalog(tmp_path)
    assert [g["game_id"] for g in games] == ["unpackaged"]
    assert games[0]["runtime"]["coverage"] == "not_packaged"
    assert games[0]["runtime"]["runnable"] is None


def test_canonical_merge_preserves_runtime_rules_without_duplicates(tmp_path):
    source = {"canonical_game_id": "native", "name": "Game", "description": "Canonical entry"}
    save(tmp_path / "source.json", {"game": source})
    (tmp_path / "rules.md").write_text("Native rules")
    save(
        tmp_path / "catalog_expansion/catalog.json",
        {
            "games": [
                {
                    "game_id": "native",
                    "name": "Game",
                    "description": "Runtime",
                    "source_record": "source.json",
                    "rules": "rules.md",
                    "runnable": True,
                }
            ]
        },
    )
    save(tmp_path / "provenance/catalog_input.json", {"games": [source]})
    games = load_catalog(tmp_path)
    assert len(games) == 1
    assert games[0]["rules"] == "Native rules"
    assert games[0]["runtime"]["runnable"] is True


@pytest.mark.parametrize("source", ["Melting Pot", "PettingZoo", "melting_pot", "pettingzoo"])
@pytest.mark.parametrize("location", ["runtime", "runtime_list", "canonical"])
def test_generation_excludes_engine_sources(source, location):
    excluded = {"game_id": "spatial"}
    if location == "canonical":
        excluded["mechanics"] = {"implementations": [{"source": source}]}
    else:
        excluded["runtime"] = {"source": [source] if location == "runtime_list" else source}
    # Names alone are not provenance: unrelated engines remain eligible.
    retained = {"game_id": "petting_zoo_board_game", "runtime": {"source": "TextArena"}}
    assert generation_catalog([excluded, retained]) == [retained]


def test_excluded_runtime_games_do_not_return_through_canonical_merge(tmp_path):
    sources = [
        {"canonical_game_id": gid, "name": gid, "description": gid,
         "implementations": [{"source": engine}]}
        for gid, engine in [("mining", "Melting Pot"), ("pursuit", "PettingZoo"), ("chess", "OpenSpiel")]
    ]
    save(tmp_path / "source.json", {"game": sources[0]})
    save(tmp_path / "catalog_expansion/catalog.json", {"games": [
        {"game_id": "mining", "name": "Mining", "description": "Mining",
         "source_record": "source.json", "rules": "missing.md", "source": "Melting Pot"}
    ]})
    save(tmp_path / "provenance/catalog_input.json", {"games": sources})
    assert [g["game_id"] for g in load_catalog(tmp_path)] == ["chess"]


def test_retired_canonical_games_do_not_return_through_canonical_merge(tmp_path):
    sources = [
        {"canonical_game_id": gid, "name": gid, "description": gid, "implementations": []}
        for gid in ("ultimatum", "dictator")
    ]
    save(tmp_path / "catalog_expansion/catalog.json", {
        "games": [],
        "retired": [{"game_id": "ultimatum", "reason": "duplicate of upstream iterated entries"}],
    })
    save(tmp_path / "provenance/catalog_input.json", {"games": sources})
    assert [g["game_id"] for g in load_catalog(tmp_path)] == ["dictator"]
