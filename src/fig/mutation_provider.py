"""Native Responses tool conversations for the packaged mutation runner."""

import copy
import json

from .providers import IncompleteResponse


def call_native(provider, prompt, payload, schema):
    provider.last_metadata = {}
    provider.last_response_text = None
    provider.last_response_values = []
    provider.last_output = None
    provider._native_pending = []
    functions = []
    for action in schema['properties']['actions']['items']['anyOf']:
        name = action['properties']['tool']['enum'][0]
        parameters = copy.deepcopy(action['properties']['arguments'])
        parameters['properties']['working_memory'] = {'type': 'string', 'maxLength': 4000}
        parameters['required'].append('working_memory')
        functions.append({'type': 'function', 'name': name, 'strict': True,
                          'description': f'{name} in the implementation workspace; retain concise working notes.',
                          'parameters': parameters})
    initial = {k: v for k, v in payload.items() if k != 'history'}
    # Format corrections must also be visible when the preceding reply made no valid call.
    history = payload.get('history', [])
    if history and history[-1].get('result', {}).get('error'):
        initial['last_error'] = history[-1]['result']['error']
    inputs = [
        {'role': 'system', 'content': prompt + '\nProtocol for this run: use the supplied native functions, '
         'one function call per turn. Put working_memory in the function arguments. Do not emit '
         'standalone action JSON or a final prose answer; completion uses the finish function.'},
        {'role': 'user', 'content': json.dumps(initial, ensure_ascii=False)},
    ]
    # Retain actual response items, including encrypted reasoning, with their corresponding outputs.
    # Earlier findings persist in the agent's explicit working memory; raw turns remain archived.
    for turn in provider._native_turns[-3:]:
        inputs.extend(turn)
    request = dict(model=provider.model, store=False, input=inputs, tools=functions,
                   tool_choice='required', parallel_tool_calls=False,
                   include=['reasoning.encrypted_content'], max_output_tokens=provider.max_output_tokens)
    if provider.reasoning_effort:
        request['reasoning'] = {'effort': provider.reasoning_effort}
    provider.last_request = request
    response = provider.create(**request)
    output = [item.model_dump(mode='json', exclude_none=True) for item in response.output]
    provider.last_output = output
    calls = [item for item in output if item['type'] == 'function_call']
    provider.last_response_text = json.dumps(calls)
    provider.last_metadata = {
        'model': response.model, 'response_id': response.id,
        'usage': response.usage.model_dump(mode='json') if response.usage else None,
        'protocol': 'native_function_calls', 'retained_turns': min(3, len(provider._native_turns)),
    }
    if response.status != 'completed':
        raise IncompleteResponse(f'Provider response incomplete: {response.status}')
    if len(calls) != 1:
        raise ValueError(f'Expected exactly one native function call, received {len(calls)}')
    arguments = json.loads(calls[0]['arguments'])
    memory = arguments.pop('working_memory', '')
    provider._native_pending = output
    action = {'tool': calls[0]['name'], 'arguments': arguments}
    return {'working_memory': memory, 'actions': [action]}


def record_results(provider, results):
    output = provider._native_pending
    if not output:
        return
    calls = [item for item in output if item['type'] == 'function_call']
    if len(calls) != len(results):
        raise ValueError('Native tool results do not match the recorded calls')
    def excerpt(value):
        if isinstance(value, list):
            return [excerpt(v) for v in value]
        if not isinstance(value, dict):
            return value
        result = {k: excerpt(v) for k, v in value.items()}
        for key in ('output', 'content'):
            text = value.get(key)
            if isinstance(text, str) and len(text) > 8000:
                result[key] = text[:4000] + '\n[tool output excerpt]\n' + text[-4000:]
                result[key + '_omitted_characters'] = len(text) - 8000
        return result

    turn = list(output)
    for call, value in zip(calls, results):
        result = excerpt(value)
        turn.append({'type': 'function_call_output', 'call_id': call['call_id'],
                     'output': json.dumps(result, ensure_ascii=False)})
    provider._native_turns.append(turn)
    provider._native_turns = provider._native_turns[-3:]
    provider._native_pending = []
