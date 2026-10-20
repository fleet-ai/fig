"""The parts of a mutation turn that never change must lead the request.

Providers cache on a prefix of the serialized request, so a volatile field placed ahead of a
static one forces the static bytes to be re-sent every turn. These tests pin the two orderings
that carry that cost: the payload's field order, and a system message that must stay byte-stable
across the exploration cutover at step 8, where the allowed tool set (and so the schema) changes.
"""

import json
from types import SimpleNamespace

from test_implementation_suite import agent_workspace

from fig.agent import MutationAgent, tool_reply_schema
from fig.execution import CheckRunner
from fig.implementation import implement
from fig.providers import OpenAIProvider

STATIC = ("request", "source_context", "authoring_recipes")
VOLATILE = ("history", "working_memory", "remaining_tokens", "remaining_steps")


def test_static_payload_fields_are_serialized_before_volatile_ones(tmp_path):
    workspace, blocked = agent_workspace(tmp_path)
    read_engine = {"tool": "read", "arguments": {"root": "games", "path": "engine.py"}}
    actions = [read_engine, read_engine, blocked]

    class Provider:
        last_metadata = {"usage": {"total_tokens": 10}}

        def __init__(self):
            self.payloads = []

        def __call__(self, prompt, payload, schema):
            self.payloads.append(list(payload))  # Insertion order is what json.dumps emits.
            return actions[len(self.payloads) - 1]

    provider = Provider()
    implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=len(actions)))

    assert provider.payloads, "the agent never called the provider"
    for keys in provider.payloads:
        assert set(STATIC) <= set(keys) and set(VOLATILE) <= set(keys)
        assert max(keys.index(k) for k in STATIC) < min(keys.index(k) for k in VOLATILE), keys


def test_static_payload_prefix_is_byte_identical_across_turns(tmp_path):
    workspace, blocked = agent_workspace(tmp_path)
    read_engine = {"tool": "read", "arguments": {"root": "games", "path": "engine.py"}}
    actions = [read_engine, read_engine, blocked]

    class Provider:
        last_metadata = {"usage": {"total_tokens": 10}}

        def __init__(self):
            self.prefixes = []

        def __call__(self, prompt, payload, schema):
            serialized = json.dumps(payload, ensure_ascii=False)
            leading = json.dumps({k: payload[k] for k in STATIC}, ensure_ascii=False)
            # The static block is a genuine prefix of the wire bytes, not merely present.
            assert serialized.startswith(leading[:-1])
            self.prefixes.append(leading)
            return actions[len(self.prefixes) - 1]

    provider = Provider()
    implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=len(actions)))
    assert len(set(provider.prefixes)) == 1, "static payload block changed between turns"


class JsonClient:
    """Minimal Responses stub for the JSON (non-native-tools) mutation path."""

    def __init__(self, replies):
        self.responses = self
        self.replies = iter(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        index = len(self.requests)
        return SimpleNamespace(
            output_text=json.dumps(next(self.replies)), model="fake-model", id=f"resp_{index}",
            status="completed", usage=SimpleNamespace(model_dump=lambda **kw: {"total_tokens": 100}))


def test_system_message_stays_stable_when_the_allowed_tool_set_narrows():
    reply = {"working_memory": "notes", "actions": [{"tool": "read",
                                                     "arguments": {"root": "games", "path": "engine.py"}}]}
    client = JsonClient([reply, reply])
    provider = OpenAIProvider(client=client)
    provider.structured_outputs = True

    payload = {"request": {}, "source_context": {}, "authoring_recipes": [], "history": [],
               "working_memory": "", "remaining_tokens": 10, "remaining_steps": 2}
    provider("Implement and check.", payload, tool_reply_schema())
    provider("Implement and check.", payload, tool_reply_schema({"write", "finish"}))

    systems = [next(m for m in r["input"] if m["role"] == "system")["content"] for r in client.requests]
    assert systems[0] == systems[1] == "Implement and check."
    # The schema travels once, in text.format; repeating it in the prompt is what used to churn.
    assert "json_schema" == client.requests[1]["text"]["format"]["type"]
    assert client.requests[0]["text"]["format"]["schema"] != client.requests[1]["text"]["format"]["schema"]
    assert not any("properties" in s for s in systems)


def test_schema_still_reaches_the_prompt_without_structured_outputs():
    reply = {"working_memory": "notes", "actions": []}
    client = JsonClient([reply])
    provider = OpenAIProvider(client=client)
    provider.structured_outputs = False

    provider("Implement and check.", {"request": {}}, tool_reply_schema())
    system = next(m for m in client.requests[0]["input"] if m["role"] == "system")["content"]
    assert system.startswith("Implement and check.")
    assert "MutationReply" in system, "json_object mode has no other statement of the schema"
    assert client.requests[0]["text"]["format"] == {"type": "json_object"}
