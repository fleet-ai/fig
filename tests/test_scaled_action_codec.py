import importlib
from pathlib import Path

import pytest


@pytest.fixture
def codec(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("scaled_action_codec")


def test_lossless_speech_encodings(codec):
    import json

    obs = {"available_actions": ["speak"]}
    for text in ["speak: hello", 'speak "hello"', 'speak({"message":"hello"})', "hello"]:
        assert json.loads(codec.encode(text, obs, 0)) == {"action_type": "speak", "argument": "hello"}


def test_does_not_choose_between_actions_or_fix_illegal_allocations(codec):
    assert codec.encode("hello", {"available_actions": ["speak", "action"]}, 0) == "hello"
    assert (
        codec.encode('speak({"unknown":"hello"})', {"available_actions": ["speak"]}, 0)
        == 'speak({"unknown":"hello"})'
    )
    assert codec.encode("0 99 0 0", {"phase": "punish"}, 0) == "[0, 99, 0, 0]"
