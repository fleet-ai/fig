import importlib.util
import json
from pathlib import Path

import pytest

from fig.agent import MutationAgent
from fig.execution import CheckRunner
from fig.provenance import validate_generation
from fig.reproduction import catalog_lock, reproduce, verify_catalog
from fig.storage import read

EXAMPLE = Path(__file__).resolve().parents[1]/'examples/reproduction'


def load_example():
    spec = importlib.util.spec_from_file_location('offline_reproduction', EXAMPLE/'offline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_both_builders_repair_checks_and_resume_without_model_calls(tmp_path):
    example = load_example()
    out = tmp_path/'run'
    assert example.run(out)['status']=='success'
    workspace=out/'build/implementation'
    manifest=read(workspace/'manifest.json')
    entry=manifest['implementations'][0]
    assert entry['validation']['executed_by']=='fig-orchestrator'
    assert all(r['passed'] for r in entry['validation']['receipts'])
    results=[read(p) for p in sorted((workspace/'agent-transcripts').glob('*/*/result.json'))]
    assert any(r.get('finished') is False and not r['result']['passed'] for r in results)
    trace=read(workspace/entry['contract'])['traces'][0]
    assert trace['version']=='fig-native-trace-1' and trace['decisions'][0]['result']['content']['after']==24
    assert entry['episode']=='episode:play' and read(workspace/entry['episode_check'])['passed']
    assert validate_generation(workspace)['status']=='success'
    class NoCalls(example.OfflineProvider):
        def __call__(self,*args):
            raise AssertionError('Completed stages must resume without generation')
    # Provider identity is part of provenance, so reuse the class and empty responses.
    result=reproduce(EXAMPLE/'offline.json',out,
        provider_factory=lambda model:example.OfflineProvider(model,[]),runner=CheckRunner(backend='local'))
    assert result['status']=='success'


def test_catalog_lock_detects_addition_and_modified_source(tmp_path):
    root=tmp_path/'catalog'
    (root/'catalog_expansion').mkdir(parents=True)
    (root/'catalog_expansion/catalog.json').write_text('{}')
    lock=catalog_lock(root)
    verify_catalog(root,lock)
    (root/'shadow.py').write_text('pass')
    with pytest.raises(ValueError,match='differs'):
        verify_catalog(root,lock)
    (root/'shadow.py').unlink()
    (root/'catalog_expansion/catalog.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='differs'):
        verify_catalog(root,lock)


def test_local_runner_timeout_and_credentials_not_inherited(tmp_path,monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','must-not-reach-generated-code')
    runner=CheckRunner(backend='local',timeout=1)
    result=runner.run(['{python}','-c','import os; assert "OPENAI_API_KEY" not in os.environ'],tmp_path,tmp_path)
    assert result['passed']
    result=runner.run(['{python}','-c','import time; time.sleep(30)'],tmp_path,tmp_path)
    assert result['timed_out'] and not result['passed']


def test_agent_tools_cannot_escape_or_overwrite_request(tmp_path):
    agent=MutationAgent(None,CheckRunner(backend='local'))
    for path in ['../escape','/tmp/escape','request.json']:
        with pytest.raises(ValueError):
            agent.tool('write',{'path':path,'content':'x'},tmp_path,tmp_path,{})


def test_failed_checks_cannot_be_claimed_as_passed(tmp_path):
    example=load_example()
    values=example.responses()
    # Never repair the initially broken adapter. Repeating finish cannot make it valid.
    coder=values['offline-mutation']
    first_finish=next(i for i,a in enumerate(coder) if a['tool']=='finish')
    values['offline-mutation']=coder[:first_finish+1]+[coder[first_finish]]*2
    with pytest.raises(StopIteration):
        reproduce(EXAMPLE/'offline.json',tmp_path/'run',
            provider_factory=lambda model:example.OfflineProvider(model,values[model]),
            runner=CheckRunner(backend='local'))
    assert not (tmp_path/'run/build/implementation/manifest.json').exists()
    assert read(tmp_path/'run/reproduction.json')['status']=='failed'


def test_output_truncation_is_explicit(tmp_path):
    result=CheckRunner(backend='local').run(['{python}','-c','print("x"*100000)'],tmp_path,tmp_path)
    assert result['passed'] and result['output_truncated']
    assert len(result['output'])<=64000


def test_changed_inputs_cannot_resume(tmp_path):
    example=load_example()
    out=tmp_path/'run'
    example.run(out)
    path=out/'reproduction-request.json'
    data=read(path)
    data['behavior']='different'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='inputs changed'):
        example.run(out)


def test_engineering_replay_runs_commands_again(tmp_path):
    from fig.reproduction import check_implementation
    example=load_example()
    out=tmp_path/'run'
    example.run(out)
    result=check_implementation(out/'build/implementation',CheckRunner(backend='local'))
    assert result['status']=='success'
    assert len(result['results'][0]['receipts'])==3  # validation, probe, and the declared producer


def test_docker_checks_are_network_isolated_and_source_read_only(tmp_path,monkeypatch):
    import fig.execution as execution
    captured=[]
    class Process:
        returncode=0
        def __init__(self,args,**kwargs):
            captured.append((args,kwargs))
        def wait(self,**kwargs):
            return 0
    monkeypatch.setattr(execution.subprocess,'Popen',Process)
    result=CheckRunner(backend='docker',image='sha256:test').run(
        ['{python}','probe.py','{games}'],tmp_path,tmp_path/'games')
    assert result['passed']
    argv,kwargs=captured[0]
    assert '--network=none' in argv and '--read-only' in argv
    assert f'{tmp_path}/games:/games:ro' in argv
    assert argv[-3:]==['python','probe.py','/games']
    assert 'OPENAI_API_KEY' not in kwargs['env']


def test_release_replay_after_moving_both_catalog_and_run(tmp_path):
    import shutil

    from fig.reproduction import replay_reproduction
    example=load_example()
    original=tmp_path/'original'
    example.run(original)
    relocated=tmp_path/'unpacked/run'
    shutil.copytree(original,relocated)
    shutil.rmtree(original)
    games=tmp_path/'unpacked/games'
    shutil.copytree(EXAMPLE/'catalog',games,ignore=shutil.ignore_patterns('__pycache__'))
    before=(relocated/'build/implementation/request.json').read_bytes()
    result=replay_reproduction(relocated,games,CheckRunner(backend='local'))
    assert result['status']=='success' and result['model_calls']==0
    assert before==(relocated/'build/implementation/request.json').read_bytes()
    (games/'claims_engine.py').write_text('raise RuntimeError("modified")')
    with pytest.raises(ValueError,match='differs'):
        replay_reproduction(relocated,games,CheckRunner(backend='local'))


def test_provider_recovers_the_first_object_of_a_concatenated_reply():
    from fig.providers import OpenAIProvider
    class Response:
        model,id,usage,status='fake-model','resp_1',None,'completed'
        def __init__(self,text):
            self.output_text=text
    class Client:
        # Only the surface OpenAIProvider touches: responses.create(...) -> output_text.
        def __init__(self,text):
            self.text,self.responses=text,self
        def create(self,**kwargs):
            return Response(self.text)
    def call(text):
        provider=OpenAIProvider(model='fake-model',client=Client(text))
        return provider,provider('prompt',{},{})

    provider,value=call('{"tool":"list","arguments":{}}')
    assert value=={'tool':'list','arguments':{}}
    assert 'recovered_from_extra_data' not in provider.last_metadata
    provider,value=call('{"tool":"list"}{"tool":"read"}')
    assert value=={'tool':'list'}  # A second concatenated object is no longer a discarded response.
    assert provider.last_metadata['recovered_from_extra_data']=={
        'recovered_characters':15,'discarded_characters':15}
    # Truncated leading text and non-object leading values are not salvageable actions.
    for text in ['not json {"tool":"list"}','{"tool":"li','[1,2]{"tool":"list"}']:
        with pytest.raises(json.JSONDecodeError):
            call(text)


def test_decode_sequence_returns_every_top_level_value():
    from fig.providers import decode_sequence
    assert decode_sequence('{"tool":"list","arguments":{}}')==[{'tool':'list','arguments':{}}]
    assert decode_sequence('{"tool":"list"}{"tool":"read"}{"tool":"run"}')==[
        {'tool':'list'},{'tool':'read'},{'tool':'run'}]
    assert decode_sequence(' {"tool":"list"}\n\n  {"tool":"read"}\t')==[{'tool':'list'},{'tool':'read'}]
    # A truncated trailing object yields the complete values before it, never a partial action.
    assert decode_sequence('{"tool":"list"}{"tool":"wri')==[{'tool':'list'}]
    assert decode_sequence('not json {"tool":"list"}')==[]
    assert decode_sequence('')==[]


class FakeUsage:
    def model_dump(self,mode='json'):
        return {'total_tokens':1234}


class FakeClient:
    # Only the surface OpenAIProvider touches: responses.create(...) -> output_text/model/id/usage/status.
    def __init__(self,text,status='completed'):
        self.text,self.status,self.responses=text,status,self
    def create(self,**kwargs):
        class Response:
            model,id,usage='fake-model','resp_1',FakeUsage()
        Response.output_text,Response.status=self.text,self.status
        return Response()


def test_explicit_reasoning_effort_is_sent_and_recorded():
    from fig.providers import OpenAIProvider

    class Client(FakeClient):
        def create(self, **kwargs):
            self.kwargs = kwargs
            return super().create(**kwargs)

    client = Client('{}')
    provider = OpenAIProvider(client=client, reasoning_effort='high')
    provider('prompt', {}, {})
    assert client.kwargs['reasoning'] == {'effort': 'high'}
    assert provider.generation_metadata['reasoning_effort'] == 'high'


def test_provider_publishes_every_decoded_value_of_a_batched_reply():
    from fig.providers import OpenAIProvider
    def call(text):
        provider=OpenAIProvider(model='fake-model',client=FakeClient(text))
        return provider,provider('prompt',{},{})

    provider,value=call('{"tool":"list","arguments":{}}')
    assert value=={'tool':'list','arguments':{}}
    assert provider.last_response_values==[value]  # Set on every successful call, not only on batches.
    provider,value=call('{"tool":"list"}{"tool":"read"}{"tool":"run"}')
    assert value=={'tool':'list'}  # The first object is still the return value.
    assert provider.last_response_values==[{'tool':'list'},{'tool':'read'},{'tool':'run'}]


def test_incomplete_status_raises_a_runtime_error_after_recording_usage():
    from fig.providers import IncompleteResponse, OpenAIProvider
    partial='{"tool":"write","arguments":{"path":"a.py","content":"# tr'
    provider=OpenAIProvider(model='fake-model',client=FakeClient(partial,'incomplete'))
    with pytest.raises(IncompleteResponse) as error:
        provider('prompt',{},{})
    assert isinstance(error.value,RuntimeError)  # Callers that catch RuntimeError keep working.
    assert provider.last_metadata['usage']=={'total_tokens':1234}  # The agent still charges these tokens.
    assert provider.last_response_text==partial


def test_catalog_lock_rejects_unpinned_symlink_dependencies(tmp_path):
    (tmp_path/'catalog_expansion').mkdir()
    (tmp_path/'catalog_expansion/catalog.json').write_text('{}')
    (tmp_path/'engine.py').symlink_to('/etc/hosts')
    with pytest.raises(ValueError,match='symlink'):
        catalog_lock(tmp_path)


def test_rate_limits_are_waited_out_not_fatal(monkeypatch):
    import httpx
    from openai import RateLimitError

    from fig.providers import OpenAIProvider

    sleeps = []
    monkeypatch.setattr('fig.providers.time.sleep', lambda s: sleeps.append(s))
    response = httpx.Response(429, request=httpx.Request('POST', 'https://api.openai.com/v1/responses'))
    error = RateLimitError('Rate limit reached for gpt-5.6 (TPM)', response=response, body=None)

    class Client(FakeClient):
        def create(self, **kwargs):
            self.calls = getattr(self, 'calls', 0) + 1
            if self.calls <= 3:
                raise error
            return super().create(**kwargs)

    provider = OpenAIProvider(client=Client('{"ok": true}'))
    assert provider('prompt', {}, {}) == {'ok': True}
    assert sleeps == [2.0, 4.0, 8.0] and provider.rate_limit_waits == 3
