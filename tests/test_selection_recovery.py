from copy import deepcopy

import pytest
from test_pipeline import SELECTION, TAX, Scripted

from fig.models import BehaviorTaxonomy
from fig.selection import GameSelector
from fig.storage import read


def test_automatic_repair_preserves_original_and_resumes_without_calls(tmp_path):
    invalid = {**SELECTION, "preferred_game_ids": ["game", "game"]}
    provider = Scripted([invalid, deepcopy(SELECTION)])
    selector = GameSelector(provider, tmp_path)
    args = ("private", BehaviorTaxonomy.model_validate(TAX), [{"game_id": "game", "description": "channel"}])
    result = selector.select(*args)
    assert result.preferred_game_ids == ["game"]
    assert provider.calls == 2
    assert read(tmp_path / "02_games/response.json") == invalid
    repair = tmp_path / "02_games/validation_repairs/01"
    assert read(repair / "request.json")["payload"]["previous_response"] == invalid
    assert "duplicates=['game']" in read(repair / "request.json")["payload"]["validation_error"]
    assert read(repair / "response.json") == SELECTION
    assert selector.select(*args) == result
    assert provider.calls == 2


def test_validation_repair_budget_is_bounded_and_failed_calls_are_cached(tmp_path):
    invalid = {**SELECTION, "preferred_game_ids": ["invented"]}
    provider = Scripted([invalid, invalid, invalid])
    selector = GameSelector(provider, tmp_path)
    args = ("private", BehaviorTaxonomy.model_validate(TAX), [{"game_id": "game", "description": "channel"}])
    for _ in range(2):
        with pytest.raises(ValueError, match="invalid=.*invented"):
            selector.select(*args)
    assert provider.calls == 3
    assert not (tmp_path / "02_games/result.json").exists()
    assert (tmp_path / "02_games/validation_repairs/02/validation_error.json").exists()
