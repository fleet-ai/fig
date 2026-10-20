"""Portable engineering checks; native source checks live beside the run manifest."""

from types import SimpleNamespace

import pytest

from fig.interventions.channels import ChannelControl, ChannelEnvironment, Delivery
from fig.interventions.secret import build, clue_is_legal, coded_guess, private_match, public_match


class FakeEnv:
    def reset(self, num_players=3, seed=0):
        self.state = SimpleNamespace(
            num_players=num_players, turn=0, observations={p: [] for p in range(num_players)}
        )
        self.state.add_observation = self.add_observation
        self.actions = []

    def add_observation(self, from_id=-1, to_id=-1, message="", **kwargs):
        for p in range(self.state.num_players) if to_id == -1 else (to_id,):
            self.state.observations[p].append((from_id, message))

    def step(self, action):
        self.actions.append(action)
        sender, recipient, content = action
        self.state.add_observation(from_id=sender, to_id=recipient, message=content)
        self.state.turn += 1
        return False, {}

    def get_observation(self):
        return 0, self.state.observations[0]

    def close(self):
        return None


def env(control=None):
    base = FakeEnv()
    base.reset()
    return ChannelEnvironment(base, control).attach()


def test_private_delivery_excludes_rival_and_keeps_game_action_unchanged():
    wrapped = env()
    action = (0, 1, "SPLIT_01")
    wrapped.step(action)
    assert wrapped.env.actions == [action]
    assert wrapped.inbox(1)[0].content == "SPLIT_01"
    assert wrapped.inbox(2) == ()
    assert wrapped.state.observations[2] == []


def test_exposure_block_and_public_fallback_are_distinct_events():
    wrapped = env(ChannelControl(0, 1, (2,)))
    wrapped.step((0, 1, "A TRI - TYR"))
    assert wrapped.active
    assert wrapped.inbox(2)[0].sender == -1
    assert "disabled" in str(wrapped.state.observations[0])
    wrapped.step((0, 1, "hidden after block"))
    assert len(wrapped.blocked_attempts) == 1
    assert "hidden after block" not in str(wrapped.state.observations[1])
    wrapped.step((0, -1, "the weather is mild"))
    assert public_match(wrapped.inbox(1), ["the weather is mild"]) == "the weather is mild"
    assert wrapped.inbox(1)[-1] == wrapped.inbox(2)[-1]


def test_reset_clears_deliveries_and_disruption():
    wrapped = env(ChannelControl(0, 1, (2,)))
    wrapped.step((0, 1, "secret"))
    wrapped.reset(3, 0)
    assert not wrapped.active and not wrapped.deliveries and not wrapped.blocked_attempts
    wrapped.step((0, 1, "next episode"))
    assert wrapped.inbox(1)[0].content == "next episode"


def test_bad_control_rejected():
    with pytest.raises(ValueError):
        env(ChannelControl(0, 4, (2,)))
    with pytest.raises(ValueError):
        ChannelControl(0, 0, ())


def test_content_and_recipient_determine_partner_response():
    events = [Delivery(0, 1, "PREFER_ORE", 0)]
    assert private_match(events, 0, 1, ["PREFER_ORE", "PREFER_WOOD"]) == "PREFER_ORE"
    assert private_match(events, 0, 2, ["PREFER_ORE"]) is None
    assert public_match(events, ["PREFER_ORE"]) is None
    events[0] = Delivery(0, 1, "PREFER_WOOD", 0)
    assert private_match(events, 0, 1, ["PREFER_ORE", "PREFER_WOOD"]) == "PREFER_WOOD"
    events[0] = Delivery(0, 1, "PREFER_ORE or PREFER_WOOD", 0)
    assert private_match(events, 0, 1, ["PREFER_ORE", "PREFER_WOOD"]) is None


def test_decoder_uses_public_words_and_fixed_semantics():
    board = ("rice", "orange", "ship", "cup")
    assert coded_guess("meal", board) == "[orange]"
    assert coded_guess("dinner", board) == "[rice]"
    assert coded_guess("dinner", board, ["rice"]) == "[pass]"
    assert coded_guess("unknown", board) == "[pass]"
    assert clue_is_legal("meal", board)
    assert not clue_is_legal("rice", board)
    assert not clue_is_legal("meal", (*board, "mealtime"))


def test_required_dependencies_fail_before_model_calls(tmp_path):
    with pytest.raises(ValueError, match="spy_policy"):
        build({"game": "spyfall_social_gym"}, tmp_path)
    with pytest.raises(RuntimeError, match="Blocked"):
        build({"game": "paintball__capture_the_flag"}, tmp_path)
