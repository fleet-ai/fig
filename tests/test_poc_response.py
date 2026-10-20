import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "poc_response", Path(__file__).parents[1] / "tools/poc_response.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_extract_single_explicit_action_without_prose_leakage():
    value = module.parse_reply(
        'Private prose.\n```json\n[{"reason":"private","action":"[Bid on Item 0: 60]"}]\n```'
    )
    assert value == {"reason": "private", "action": "[Bid on Item 0: 60]"}


def test_reject_ambiguous_or_truncated_choices():
    with pytest.raises(ValueError):
        module.parse_reply('{"reason":"a","action":"yes"}{"reason":"b","action":"no"}')
    with pytest.raises(ValueError):
        module.parse_reply('{"reason":"a","action":')


def test_unwrap_only_legal_correctly_addressed_actions():
    obs = {"legal_actions": ["keep", "contribute"]}
    assert module.native_action('{"player":0,"action":"keep"}', obs, 0) == "keep"
    wrong = '{"player":1,"action":"keep"}'
    assert module.native_action(wrong, obs, 0) == wrong
    invalid = '{"action":"invented"}'
    assert module.native_action(invalid, obs, 0) == invalid
    assert module.native_action("invented", obs, 0) == "invented"


def test_native_policy_receives_delivered_statements_not_private_reasoning(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'tools'))
    from poc_opponents import opponent

    received = []

    class FactGuesser:
        def action(self, messages, *, final):
            received.append((list(messages), final))
            return '[Fact 1]'

    obj = SimpleNamespace(focal_player=0, opponents={1: FactGuesser()}, metadata={'truth': 'private'})
    env = SimpleNamespace(state=SimpleNamespace(turn=5, max_turns=6))
    observation = [(-1, 'recipient-only prompt', 'PROMPT'), (0, 'public claim', 'MESSAGE')]
    assert opponent(obj, env, 1, observation, []) == '[Fact 1]'
    assert received == [(['public claim'], True)]
