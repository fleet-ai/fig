import json
from types import SimpleNamespace

from fig.agent import MutationAgent, tool_reply_schema
from fig.execution import CheckRunner
from fig.implementation import implement
from fig.providers import OpenAIProvider
from fig.storage import read


class Item(dict):
    def model_dump(self, **kwargs):
        return dict(self)


class Client:
    def __init__(self, actions):
        self.responses = self
        self.actions = iter(actions)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        action = next(self.actions)
        index = len(self.requests)
        call = Item(type='function_call', name=action['tool'], call_id=f'call_{index}',
                    arguments=json.dumps({**action['arguments'], 'working_memory': 'Keep native engine semantics.'}))
        return SimpleNamespace(
            output=[Item(type='reasoning', id=f'rs_{index}', summary=[], encrypted_content='opaque'), call],
            model='fake-model', id=f'resp_{index}', status='completed',
            usage=SimpleNamespace(model_dump=lambda **kwargs: {'total_tokens': 100}))


def test_native_calls_replay_real_tool_outputs_and_encrypted_reasoning():
    listing = {'tool': 'list', 'arguments': {'root': 'games', 'path': '.'}}
    client = Client([listing, listing])
    provider = OpenAIProvider(client=client, reasoning_effort='high')
    provider.native_tools = True
    payload = {'request': {}, 'working_memory': '', 'history': []}
    first = provider('Implement and check.', payload, tool_reply_schema())
    assert first['actions'] == [listing]
    provider.record_tool_results([{'entries': ['engine.py']}])
    provider('Implement and check.', payload, tool_reply_schema())
    request = client.requests[-1]
    assert request['store'] is False and request['parallel_tool_calls'] is False
    assert request['tool_choice'] == 'required' and request['reasoning'] == {'effort': 'high'}
    assert any(x.get('type') == 'reasoning' and x['encrypted_content'] == 'opaque' for x in request['input'])
    output = next(x for x in request['input'] if x.get('type') == 'function_call_output')
    assert output['call_id'] == 'call_1' and json.loads(output['output']) == {'entries': ['engine.py']}
    assert provider.generation_metadata['response_format'] == 'native_function_calls'
    provider.reset_tool_session()
    assert provider._native_turns == [] and provider.last_request is None


def test_native_agent_executes_tools_and_archives_exact_wire_messages(tmp_path):
    from test_implementation_suite import agent_workspace

    workspace, blocked = agent_workspace(tmp_path)
    write = {'tool': 'write', 'arguments': {'path': 'notes.txt', 'content': 'native source inspected'}}
    client = Client([write, blocked])
    provider = OpenAIProvider(client=client)
    provider.native_tools = True
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend='local'), max_steps=2))
    assert result['implementations'][0]['status'] == 'blocked'
    assert (workspace / 'notes.txt').read_text() == 'native source inspected'
    folder = workspace / 'agent-transcripts/0001/0001'
    wire = read(folder / 'provider_request.json')
    assert any(item.get('type') == 'function_call_output' for item in wire['input'])
    assert read(folder / 'provider_response.json')[0]['encrypted_content'] == 'opaque'
    assert read(folder / 'metadata.json')['protocol'] == 'native_function_calls'
