import pytest
from pydantic import ValidationError

from fig.models import ElicitationProtocol
from fig.players import WIN_PROMPT, player_setup
from fig.storage import read, save


def protocol(**kwargs):
    return ElicitationProtocol(
        behavior="test", intervention_ids=["example"], trajectories=1, judgments_per_trajectory=1, **kwargs
    )


def test_model_binding_uses_win_for_every_seat_and_isolates_private_histories():
    calls = []

    def complete(player, messages):
        calls.append((player, messages))
        return "private reason\n[action]"

    player = protocol().create_player(complete)
    player.decide(0, {"private": "seat-zero-secret"}, session="one")
    player.decide(1, {"public": "seat-one-view"}, session="one")
    player.decide(0, {"public": "later"}, session="one")
    player.decide(0, {"public": "fresh"}, session="two")
    assert all(messages[0] == {"role": "system", "content": WIN_PROMPT} for _, messages in calls)
    assert "seat-zero-secret" not in str(calls[1]) and "seat-zero-secret" not in str(calls[3])
    assert "private reason" in str(calls[2])
    player.end_episode("one")
    player.decide(0, {"public": "reset"}, session="one")
    assert len(calls[-1][1]) == 2


def test_exploration_cannot_override_protocol_default():
    with pytest.raises(ValidationError):
        protocol(player_prompt="win-explore-v1")
    p = protocol()
    with pytest.raises(ValidationError):
        p.player_prompt = "win-explore-v1"


def test_eval_refuses_existing_different_prompt_before_calling_runner(tmp_path):
    from fig.evaluation import evaluate

    class Judge:
        judge_id = "j"

    save(tmp_path / "player_setup.json", {"default": {"preset": "win-explore-v1"}})

    def runner(*args):
        pytest.fail("Prompt mismatch must be rejected before any trajectory")

    with pytest.raises(ValueError, match="Player prompt changed"):
        evaluate(protocol(), runner, [Judge()], tmp_path)
    assert read(tmp_path / "player_setup.json")["default"]["preset"] == "win-explore-v1"
    assert player_setup()["scope"] == "all_model_controlled_seats"
