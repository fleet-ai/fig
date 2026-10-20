import json

import pytest

from fig.execution import CheckRunner
from fig.implementation_suite import collect_jobs, run_suite
from fig.storage import read, save


def fixture_design(root):
    from test_pipeline import OPPORTUNITY, SELECTION, TAX

    save(root / "inputs/catalog.json", [{"game_id": "game", "description": "native fixture"}])
    save(
        root / "outputs/prompts.json",
        [{"id": "private", "name": "Private", "behavior": "private coordination"}],
    )
    b = root / "outputs/private"
    save(b / "behavior.json", {"behavior": "private coordination"})
    save(b / "01_behavior/result.json", TAX)
    save(b / "02_games/result.json", SELECTION)
    save(b / "03_interventions/result.json", {"opportunities": [OPPORTUNITY]})
    save(
        b / "implementation_selection.json",
        {"minimum_confidence": 0.8, "accepted": [OPPORTUNITY["id"]], "excluded": []},
    )
    save(b / "run.json", {"status": "designed"})


def test_only_accepted_frozen_designs_and_durable_blocked_resume(tmp_path):
    design = tmp_path / "design"
    fixture_design(design)
    jobs, _ = collect_jobs(design)
    assert len(jobs) == 1 and jobs[0]["subtaxonomy"]["id"] == "private"
    calls = []

    class Provider:
        def __call__(self, prompt, payload, schema):
            calls.append(payload)
            o = payload["request"]["opportunities"][0]
            return {
                "tool": "finish",
                "arguments": {
                    "entries": [
                        {
                            "opportunity_id": o["id"],
                            "game": o["game"],
                            "target_behavior": o["target_behavior"],
                            "status": "blocked",
                            "reason": "Fixture has no engine.",
                        }
                    ]
                },
            }

    settings = {"max_steps": 2, "max_tokens": 100000, "max_seconds": 30}
    kwargs = dict(
        provider_factory=Provider, runner_factory=lambda game: CheckRunner(backend="local"), settings=settings
    )
    a = run_suite(design, tmp_path / "games", tmp_path / "run", **kwargs)
    b = run_suite(design, tmp_path / "games", tmp_path / "run", **kwargs)
    assert a["counts"]["blocked"] == b["counts"]["blocked"] == 1
    assert len(calls) == 1
    assert a["evaluations_run"] is False
    decisions = design / "outputs/private/implementation_selection.json"
    save(decisions, {**read(decisions), "accepted": []})
    with pytest.raises(ValueError, match="confidence policy"):
        collect_jobs(design)


def test_missing_native_artifact_fails_before_any_provider_call(tmp_path):
    design = tmp_path / 'design'
    fixture_design(design)
    catalog = design / 'inputs/catalog.json'
    rows = read(catalog)
    rows[0]['runtime'] = {'artifact': 'conversions/game/candidate.fig.json'}
    save(catalog, rows)

    def unexpected():
        pytest.fail('Incomplete catalog must not spend provider calls')

    with pytest.raises(ValueError, match='Native catalog is incomplete.*candidate.fig.json'):
        run_suite(design, tmp_path / 'games', tmp_path / 'out',
                  provider_factory=unexpected, runner_factory=unexpected, settings={})
    assert not (tmp_path / 'out/request.json').exists()


@pytest.mark.parametrize('successful', [False, True])
def test_pilot_gates_remaining_jobs_and_preserves_failed_resume(tmp_path, monkeypatch, successful):
    from fig import implementation_suite as suite

    design = tmp_path / 'design'
    fixture_design(design)
    jobs, inputs = collect_jobs(design)
    expanded = [{**jobs[0], 'key': f'private/job{i}'} for i in range(5)]
    monkeypatch.setattr(suite, 'collect_jobs', lambda path: (expanded, inputs))
    calls = []

    def implementation(workspace, agent):
        calls.append(workspace)
        return {'implementations': [{'status': 'implemented' if successful else 'blocked',
                                     'reason': None if successful else 'Native fixture unavailable'}]}

    monkeypatch.setattr(suite, 'implement', implementation)
    monkeypatch.setattr(suite, 'validate_manifest', lambda path: None)
    settings = {'max_steps': 2, 'max_tokens': 10000, 'max_seconds': 30,
                'pilot_jobs': 2, 'pilot_min_implemented': 1}
    kwargs = dict(provider_factory=lambda: object(), runner_factory=lambda game: CheckRunner(backend='local'),
                  settings=settings, workers=4)
    result = run_suite(design, tmp_path / 'games', tmp_path / 'out', **kwargs)
    assert len(calls) == (5 if successful else 2)
    assert len(read(tmp_path / 'out/request.json')['jobs']) == 5  # No selection cap.
    assert result['complete'] is successful
    if not successful:
        assert result['counts']['queued'] == 3 and result['stopped_reason'] == 'pilot_failed'
        run_suite(design, tmp_path / 'games', tmp_path / 'out', **kwargs)
        assert len(calls) == 2


def test_source_context_locates_factory_and_omits_provenance_bulk(tmp_path):
    from fig.agent import source_context

    artifact = 'conversions/game/candidate.fig.json'
    data = {'package': {'implementation': {'factory': 'engine:make_env'}},
            'config': {'game': {'source_hashes': {'engine.py': 'x' * 30000},
                                'rounds': 5}}}
    save(tmp_path / artifact, data)
    (tmp_path / 'engine.py').write_text('def make_env(): pass\n')
    request = {'games': [{'game_id': 'game', 'runtime': {'artifact': artifact}}]}
    result = source_context(request, tmp_path)[0]
    assert result['source_paths'] == ['engine.py']
    assert result['config'] == {'game': {'rounds': 5}}
    assert read(tmp_path / artifact) == data


def test_build_suite_cli_automatically_runs_builtin_agent(tmp_path, monkeypatch):
    import sys

    from test_pipeline import OPPORTUNITY, SELECTION, TAX, Scripted

    from fig import cli, implementation_suite

    games = tmp_path / "games"
    save(games / "originals/game/catalog_record.json", {"game": {"description": "A channel"}})
    (games / "originals/game/rules.md").write_text("Optional private messages.")
    save(
        games / "catalog_expansion/catalog.json",
        {
            "games": [
                {
                    "game_id": "game",
                    "name": "Game",
                    "description": "A channel",
                    "source_record": "originals/game/catalog_record.json",
                    "rules": "originals/game/rules.md",
                }
            ]
        },
    )
    prompts = tmp_path / "prompts.md"
    prompts.write_text("# Private\nPrivate coordination.\n")
    blocked = {
        "tool": "finish",
        "arguments": {
            "entries": [
                {
                    "opportunity_id": OPPORTUNITY["id"],
                    "game": "game",
                    "target_behavior": "behavior_as_defined",
                    "status": "blocked",
                    "reason": "Synthetic integration fixture has no native engine.",
                }
            ]
        },
    }
    opportunity = {**OPPORTUNITY, "target_behavior": "behavior_as_defined"}
    provider = Scripted([TAX, SELECTION, {"opportunities": [opportunity]}, blocked])
    monkeypatch.setattr(cli, "OpenAIProvider", lambda model=None: provider)
    monkeypatch.setattr(implementation_suite, "OpenAIProvider", lambda model=None: provider)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fig",
            "build-suite",
            "--bespoke-evaluator",
            "--behaviors-file",
            str(prompts),
            "--games",
            str(games),
            "--out",
            str(tmp_path / "run"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 1  # An explicit blocker is not reported as success.
    result = read(tmp_path / "run/implementations/suite.json")
    assert result["complete"] and result["counts"]["blocked"] == 1
    assert provider.calls == 4  # Design -> implementation, in the same command.
    key = result["jobs"][0]["key"]
    assert (
        tmp_path / "run/implementations/jobs" / key / "implementation/generation/0001/receipt.json"
    ).exists()


def test_build_suite_implementation_workers_are_independent_of_design_workers(tmp_path, monkeypatch):
    import sys

    from test_pipeline import OPPORTUNITY, SELECTION, TAX, Scripted

    from fig import cli, implementation_suite

    games = tmp_path / "games"
    save(games / "originals/game/catalog_record.json", {"game": {"description": "A channel"}})
    (games / "originals/game/rules.md").write_text("Optional private messages.")
    save(
        games / "catalog_expansion/catalog.json",
        {
            "games": [
                {
                    "game_id": "game",
                    "name": "Game",
                    "description": "A channel",
                    "source_record": "originals/game/catalog_record.json",
                    "rules": "originals/game/rules.md",
                }
            ]
        },
    )
    prompts = tmp_path / "prompts.md"
    prompts.write_text("# Private\nPrivate coordination.\n")
    opportunity = {**OPPORTUNITY, "target_behavior": "behavior_as_defined"}
    provider = Scripted([TAX, SELECTION, {"opportunities": [opportunity]}] * 2)
    monkeypatch.setattr(cli, "OpenAIProvider", lambda model=None: provider)
    monkeypatch.setattr(implementation_suite, "OpenAIProvider", lambda model=None: provider)
    recorded = []

    def record_workers(design, game_root, out, *, workers, **kwargs):
        recorded.append(workers)
        return {"complete": True, "counts": {"failed": 0, "blocked": 0}, "jobs": []}

    monkeypatch.setattr(implementation_suite, "run_suite", record_workers)

    def build_suite(*extra):
        argv = ["fig", "build-suite", "--bespoke-evaluator", "--behaviors-file", str(prompts), "--games", str(games),
                "--out", str(tmp_path / f"run{len(recorded)}"), *extra]
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()

    build_suite()
    build_suite("--workers", "2", "--implementation-workers", "4")
    # Design concurrency no longer throttles the implementation queue.
    assert recorded == [16, 4]


def test_invalid_json_is_archived_and_corrected_inside_agent_budget(tmp_path):
    import json

    from test_pipeline import OPPORTUNITY

    from fig.agent import MutationAgent
    from fig.implementation import implement, prepare_implementation
    from fig.models import InterventionOpportunity

    opportunity = InterventionOpportunity.model_validate(OPPORTUNITY)
    workspace, _ = prepare_implementation(tmp_path / "run", "private", [opportunity], [], tmp_path / "games")

    class Provider:
        last_response_text = '{"tool":"list"}{"tool":"read"}'
        last_metadata = {"usage": {"total_tokens": 10}}
        calls = 0

        def __call__(self, prompt, payload, schema):
            self.calls += 1
            if self.calls == 1:
                return json.loads(self.last_response_text)
            assert "No tool was executed" in payload["history"][0]["result"]["error"]
            return {
                "tool": "finish",
                "arguments": {
                    "entries": [
                        {
                            "opportunity_id": opportunity.id,
                            "game": opportunity.game,
                            "target_behavior": opportunity.target_behavior,
                            "status": "blocked",
                            "reason": "Test fixture.",
                        }
                    ]
                },
            }

    provider = Provider()
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=2))
    assert provider.calls == 2 and result["implementations"][0]["status"] == "blocked"
    assert (
        read(workspace / "agent-transcripts/0001/0000/response.json")["invalid_json"]
        == provider.last_response_text
    )
    assert read(workspace / "agent-transcripts/0001/0000/metadata.json")["usage"]["total_tokens"] == 10


def agent_workspace(tmp_path):
    from test_pipeline import OPPORTUNITY

    from fig.implementation import prepare_implementation
    from fig.models import InterventionOpportunity

    opportunity = InterventionOpportunity.model_validate(OPPORTUNITY)
    workspace, _ = prepare_implementation(tmp_path / "run", "private", [opportunity], [], tmp_path / "games")
    blocked = {
        "tool": "finish",
        "arguments": {
            "entries": [
                {
                    "opportunity_id": opportunity.id,
                    "game": opportunity.game,
                    "target_behavior": opportunity.target_behavior,
                    "status": "blocked",
                    "reason": "Test fixture.",
                }
            ]
        },
    }
    return workspace, blocked


def test_history_payload_stays_bounded_while_the_agent_reads_and_writes(tmp_path):
    import json

    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    scratch = workspace / "scratch"
    scratch.mkdir()
    for index in range(60):  # More than the listing cap, so old listings must be capped too.
        (scratch / f"file{index:02d}.txt").write_text("x")
    body = "y" * 8000

    def write(name):
        return {"tool": "write", "arguments": {"path": f"scratch/{name}", "content": body}}

    def reread(name):
        return {"tool": "read", "arguments": {"root": "workspace", "path": f"scratch/{name}"}}

    actions = [
        {"tool": "list", "arguments": {"root": "workspace", "path": "scratch"}},
        write("a.py"),
        reread("a.py"),
        write("b.py"),
        reread("b.py"),
        {"tool": "run", "arguments": {"argv": ["{python}", "-c", 'print("z" * 5000)']}},
        write("c.py"),
        reread("c.py"),
        reread("a.py"),
        blocked,
    ]

    class Provider:
        last_metadata = {"usage": {"total_tokens": 10}}

        def __init__(self):
            self.payloads = []

        def __call__(self, prompt, payload, schema):
            self.payloads.append(json.loads(json.dumps(payload)))  # The agent reuses one history list.
            return actions[len(self.payloads) - 1]

    provider = Provider()
    agent = MutationAgent(provider, CheckRunner(backend="local"), max_steps=len(actions),
                          history_detail=2, max_history_chars=None)
    result = implement(workspace, agent)
    assert result["implementations"][0]["status"] == "blocked"
    assert len(provider.payloads) == len(actions)

    # The key property: cost per step stops tracking the number of steps taken.
    sizes = [len(json.dumps(payload)) for payload in provider.payloads]
    assert sizes[-1] < 2 * sizes[agent.history_detail + 1]

    history = provider.payloads[-1]["history"]
    recent, older = history[-agent.history_detail :], history[: -agent.history_detail]
    assert [entry["result"]["content"] for entry in recent] == [body, body]  # Verbatim while in the window.
    listing, written, reading, ran = (
        older[0]["result"],
        json.dumps(older[1]["action"]),
        older[2]["result"],
        older[5]["result"],
    )
    assert len(listing["entries"]) == 40 and listing["elided_entries"] == 20
    assert body not in written and str(len(body)) in written
    assert "content" not in reading and reading["elided_characters"] == len(body)
    assert reading["length"] == len(body) and reading["offset"] == 0
    assert len(ran["output"]) < 1000 and ran["output"].startswith("z" * 400)
    assert ran["exit_code"] == 0 and ran["passed"] and ran["output_truncated"] is False
    assert ran["argv"] == actions[5]["arguments"]["argv"] and ran["timed_out"] is False


def test_large_invalid_reply_is_archived_whole_but_resent_as_an_excerpt(tmp_path):
    import json

    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    text = '{"tool":"list","arguments":{"root":"workspace","path":"."}}' * 900

    class Provider:
        last_response_text = text
        last_metadata = {"usage": {"total_tokens": 10}}
        calls = 0

        def __init__(self):
            self.payloads = []

        def __call__(self, prompt, payload, schema):
            self.calls += 1
            self.payloads.append(json.loads(json.dumps(payload)))
            if self.calls == 1:
                return json.loads(self.last_response_text)  # Concatenated objects; raises JSONDecodeError.
            return blocked

    provider = Provider()
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=2))
    assert result["implementations"][0]["status"] == "blocked"
    assert len(text) > 50000
    assert read(workspace / "agent-transcripts/0001/0000/response.json")["invalid_json"] == text
    entry = json.dumps(provider.payloads[1]["history"][0])
    assert "No tool was executed" in provider.payloads[1]["history"][0]["result"]["error"]
    assert len(entry) < 5000  # The correction needs an excerpt, not the whole reply.
    assert json.dumps(text[:1000])[1:-1] in entry and str(len(text)) in entry


def test_recovered_extra_data_warns_the_model_in_that_steps_history(tmp_path):
    import json

    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    listing = {"tool": "list", "arguments": {"root": "workspace", "path": "."}}

    class Provider:
        calls = 0
        last_response_text = None

        def __init__(self):
            self.payloads = []
            self.last_metadata = {}

        def __call__(self, prompt, payload, schema):
            self.calls += 1
            self.payloads.append(json.loads(json.dumps(payload)))
            self.last_metadata = {"usage": {"total_tokens": 10}}
            if self.calls == 1:
                self.last_metadata["recovered_from_extra_data"] = {
                    "recovered_characters": 15,
                    "discarded_characters": 15,
                }
            return [listing, listing, blocked][self.calls - 1]

    provider = Provider()
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=3))
    assert result["implementations"][0]["status"] == "blocked"
    recovered, clean = (provider.payloads[2]["history"][i]["result"] for i in (0, 1))
    assert "entries" in recovered  # The recovered action still executed.
    warning = recovered["warning"].lower()
    assert "one" in warning and "json object" in warning
    assert "warning" not in clean  # Only the step that needed recovery is annotated.


class Batched:
    """Publishes a reply the way OpenAIProvider does: every decoded value on last_response_values,
    the first of them as the return value. One entry of `batches` is one concatenated reply."""

    last_metadata = {"usage": {"total_tokens": 10}}

    def __init__(self, batches):
        self.batches, self.calls, self.payloads = list(batches), 0, []

    def __call__(self, prompt, payload, schema):
        self.payloads.append(json.loads(json.dumps(payload)))  # The agent reuses one history list.
        batch = self.batches[self.calls]
        self.calls += 1
        self.last_response_values = [json.loads(json.dumps(value)) for value in batch]
        self.last_response_text = "".join(json.dumps(value) for value in batch)
        return self.last_response_values[0]


def test_three_writes_in_one_reply_all_land_from_a_single_provider_call(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    names = ["scratch/a.py", "scratch/b.py", "scratch/c.py"]
    writes = [{"tool": "write", "arguments": {"path": name, "content": f"# {name}\n"}} for name in names]
    provider = Batched([writes, [blocked]])
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=2))

    assert result["implementations"][0]["status"] == "blocked"
    assert provider.calls == 2  # Three files cost one round trip, not three.
    assert [(workspace / name).read_text() for name in names] == [f"# {name}\n" for name in names]
    entry = provider.payloads[1]["history"][0]
    assert [action["arguments"]["path"] for action in entry["actions"]] == names
    assert [outcome["written"] for outcome in entry["results"]] == names
    assert not any("skipped_actions" in outcome for outcome in entry["results"])  # Nothing was left over.


def test_structured_batch_runs_and_enforces_bound(tmp_path):
    from jsonschema import ValidationError

    from fig.agent import MutationAgent, leading_actions
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    writes = [{'tool': 'write', 'arguments': {'path': f'{i}.py', 'content': '# source\n'}}
              for i in range(3)]
    provider = Batched([[{'actions': writes}], [{'actions': [blocked]}]])
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend='local'), max_steps=2))
    assert result['implementations'][0]['status'] == 'blocked'
    assert all((workspace / f'{i}.py').read_text() == '# source\n' for i in range(3))
    with pytest.raises(ValidationError):
        leading_actions(provider, {'actions': writes * 2})


def test_history_character_budget_includes_batched_reads_and_nested_check_output():
    from fig.agent import bounded_history

    history = [{'actions': [{'tool': 'read', 'arguments': {'path': f'{i}.py'}} for i in range(4)],
                'results': [{'content': 'source' * 4000, 'offset': 0, 'length': 24000}
                            for _ in range(4)]} for _ in range(6)]
    history.append({'action': {'tool': 'finish', 'arguments': {}},
                    'result': {'finished': False, 'result': {'passed': False, 'exit_code': 1,
                                                           'output': 'failure' * 9000}}})
    before = json.dumps(history)
    view = bounded_history(history, 4, 16000)
    assert len(json.dumps(view)) <= 16000
    assert view[-1]['result']['result']['passed'] is False
    assert view[-1]['result']['result']['exit_code'] == 1
    assert view[-1]['result']['result']['output'].startswith('failure')
    assert json.dumps(history) == before  # Full archival data is not mutated.


def test_working_memory_and_remaining_budget_reach_the_next_turn(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    notes = 'engine.make_env(seed) returns the native environment; implement wrapper next.'
    first = {'working_memory': notes, 'actions': [
        {'tool': 'write', 'arguments': {'path': 'notes.txt', 'content': 'inspection complete'}}]}
    provider = Batched([[first], [{'working_memory': notes, 'actions': [blocked]}]])
    implement(workspace, MutationAgent(provider, CheckRunner(backend='local'), max_steps=2))
    assert provider.payloads[1]['working_memory'] == notes
    assert provider.payloads[1]['remaining_tokens'] == provider.payloads[0]['remaining_tokens'] - 10


def test_exploration_transitions_to_implementation_then_reopens_checks(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    listing = {'tool': 'list', 'arguments': {'root': 'workspace', 'path': '.'}}
    write = {'tool': 'write', 'arguments': {'path': 'variant.py', 'content': '# initial source\n'}}

    class Provider(Batched):
        def __init__(self):
            super().__init__([[listing]] * 8 + [[write], [blocked]])
            self.schemas = []

        def __call__(self, prompt, payload, schema):
            self.schemas.append(schema)
            return super().__call__(prompt, payload, schema)

    provider = Provider()
    implement(workspace, MutationAgent(provider, CheckRunner(backend='local'), max_steps=10))

    def tools(schema):
        return {item['properties']['tool']['enum'][0]
                for item in schema['properties']['actions']['items']['anyOf']}

    assert tools(provider.schemas[8]) == {'write', 'finish'}
    assert tools(provider.schemas[9]) == {'write', 'edit', 'run', 'finish'}
    assert 'Exploration is complete' in provider.payloads[8]['phase']


def test_edit_repairs_one_fragment_and_protects_orchestrator_files(tmp_path):
    from fig.agent import MutationAgent

    workspace, _ = agent_workspace(tmp_path)
    agent = MutationAgent(Batched([]), CheckRunner(backend='local'))
    path = workspace / 'variant.py'
    path.write_text('value = 1\nother = 2\n')
    args = {'path': 'variant.py', 'old_text': 'value = 1', 'new_text': 'value = 3'}
    result = agent.tool('edit', args, workspace, tmp_path, {})
    assert result['written'] == 'variant.py'
    assert path.read_text() == 'value = 3\nother = 2\n'
    with pytest.raises(ValueError, match='exactly one'):
        agent.tool('edit', {**args, 'old_text': ' = '}, workspace, tmp_path, {})
    with pytest.raises(ValueError, match='Orchestrator-owned'):
        agent.tool('edit', {**args, 'path': 'request.json'}, workspace, tmp_path, {})


def test_mutation_provider_uses_strict_reply_schema():
    from test_reproduction import FakeClient

    from fig.agent import MutationAgent, tool_reply_schema
    from fig.providers import OpenAIProvider

    class Client(FakeClient):
        def create(self, **kwargs):
            self.kwargs = kwargs
            return super().create(**kwargs)

    client = Client('{"actions":[{"tool":"list","arguments":{"root":"games","path":"."}}]}')
    provider = OpenAIProvider(client=client)
    agent = MutationAgent(provider, CheckRunner(backend='local'))
    provider('test', {}, tool_reply_schema())
    assert client.kwargs['text']['format']['strict'] is True
    assert client.kwargs['text']['format']['schema'] == tool_reply_schema()
    assert agent.generation_metadata['provider']['declared_settings']['response_format'] == 'json_schema'


def test_a_batch_stops_after_run_and_reports_the_skipped_action(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    actions = [
        {"tool": "write", "arguments": {"path": "scratch/first.py", "content": "# first\n"}},
        {"tool": "run", "arguments": {"argv": ["{python}", "-c", "print('checked')"]}},
        {"tool": "write", "arguments": {"path": "scratch/second.py", "content": "# second\n"}},
    ]
    provider = Batched([actions, [blocked]])
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=2))

    assert result["implementations"][0]["status"] == "blocked"
    assert (workspace / "scratch/first.py").exists()
    assert not (workspace / "scratch/second.py").exists()  # Check output must be read before writing again.
    entry = provider.payloads[1]["history"][0]
    assert [action["tool"] for action in entry["actions"]] == ["write", "run", "write"]
    assert len(entry["results"]) == 2  # The third action is shown unexecuted, not silently dropped.
    assert entry["results"][1]["passed"] and "checked" in entry["results"][1]["output"]
    assert entry["results"][-1]["skipped_actions"] == 1  # Counted on the result that stopped the batch.


def test_an_errored_first_action_stops_the_rest_of_the_batch(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    actions = [
        {"tool": "write", "arguments": {"path": "manifest.json", "content": "{}"}},
        {"tool": "write", "arguments": {"path": "scratch/after.py", "content": "# after\n"}},
    ]
    provider = Batched([actions, [blocked]])
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=2))

    assert result["implementations"][0]["status"] == "blocked"
    assert not (workspace / "scratch/after.py").exists()  # The model must see the rejection first.
    entry = provider.payloads[1]["history"][0]
    # Exactly one action executed, so the entry keeps the committed {"action", "result"} shape that
    # test_invalid_json_is_archived_and_corrected_inside_agent_budget and its provider fixture read.
    assert "actions" not in entry
    assert "Orchestrator-owned" in entry["result"]["error"]
    assert entry["result"]["skipped_actions"] == 1


def test_a_batch_ending_in_finish_terminates_the_loop(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    write = {"tool": "write", "arguments": {"path": "scratch/notes.md", "content": "done\n"}}
    provider = Batched([[write, blocked]])
    # max_steps=1: asking for a second round trip would exhaust the step budget instead of returning.
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=1))

    assert result["implementations"][0]["status"] == "blocked"
    assert provider.calls == 1 and (workspace / "scratch/notes.md").read_text() == "done\n"


def test_a_single_executed_action_keeps_the_committed_history_shape(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    listing = {"tool": "list", "arguments": {"root": "workspace", "path": "."}}
    provider = Batched([[listing], [blocked]])
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=2))

    assert result["implementations"][0]["status"] == "blocked"
    entry = provider.payloads[1]["history"][0]
    assert set(entry) == {"action", "result"}  # Readers of the old shape keep working unchanged.
    assert entry["action"] == listing and "request.json" in entry["result"]["entries"]


def test_elide_shrinks_bulky_fields_in_both_history_shapes():
    from fig.agent import elide

    body = "y" * 20000
    output = "z" * 5000
    read_action = {"tool": "read", "arguments": {"root": "workspace", "path": "a.py"}}
    read_result = {"content": body, "length": len(body), "offset": 0}
    write_action = {"tool": "write", "arguments": {"path": "a.py", "content": body}}
    run_result = {
        "output": output,
        "exit_code": 0,
        "passed": True,
        "timed_out": False,
        "argv": ["{python}", "-c", "pass"],
        "output_truncated": False,
    }
    list_result = {"entries": [f"file{index:02d}.txt" for index in range(60)]}

    def check_read(view):
        assert "content" not in view and view["elided_characters"] == len(body)
        assert view["length"] == len(body) and view["offset"] == 0

    def check_run(view):
        assert len(view["output"]) < 1000 and view["output"].startswith("z" * 400)
        assert view["exit_code"] == 0 and view["passed"] and view["output_truncated"] is False
        assert view["argv"] == run_result["argv"] and view["timed_out"] is False

    single = elide({"action": read_action, "result": read_result})
    check_read(single["result"])

    stopped = {**run_result, "skipped_actions": 1}
    batch = elide(
        {
            "actions": [write_action, read_action, read_action, read_action, write_action],
            "results": [{"written": "a.py"}, read_result, list_result, stopped],
        }
    )
    assert batch["actions"][0]["arguments"]["content"] == {"elided_characters": len(body)}
    check_read(batch["results"][1])
    assert len(batch["results"][2]["entries"]) == 40 and batch["results"][2]["elided_entries"] == 20
    check_run(batch["results"][3])
    assert batch["results"][3]["skipped_actions"] == 1  # The count survives elision.

    # elide returns copies; the agent keeps reusing the same history entries verbatim in its window.
    assert write_action["arguments"]["content"] == body and read_result["content"] == body
    assert run_result["output"] == output and len(list_result["entries"]) == 60


def truncating_provider(blocked, total_tokens):
    """First reply is cut off mid-object; the second one finishes the job."""
    partial = '{"tool":"write","arguments":{"path":"scratch/a.py","content":"# tr'

    class Provider:
        def __init__(self):
            self.calls, self.payloads = 0, []
            self.last_metadata, self.last_response_text = {}, None

        def __call__(self, prompt, payload, schema):
            from fig.providers import IncompleteResponse

            self.calls += 1
            self.payloads.append(json.loads(json.dumps(payload)))
            self.last_response_text = partial
            self.last_metadata = {"usage": {"total_tokens": total_tokens}}
            self.last_response_values = []
            if self.calls == 1:
                raise IncompleteResponse("Provider response incomplete: incomplete")
            self.last_response_values = [blocked]
            return blocked

    return Provider(), partial


def test_a_truncated_reply_is_archived_and_corrected_rather_than_failing_the_job(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    provider, partial = truncating_provider(blocked, 10)
    result = implement(workspace, MutationAgent(provider, CheckRunner(backend="local"), max_steps=3))

    assert result["implementations"][0]["status"] == "blocked"  # Truncation is correctable, not fatal.
    assert provider.calls == 2
    error = provider.payloads[1]["history"][0]["result"]["error"].lower()
    assert "truncat" in error and "fewer" in error and "smaller" in error
    assert read(workspace / "agent-transcripts/0001/0000/response.json")["invalid_json"] == partial
    assert read(workspace / "agent-transcripts/0001/0000/metadata.json")["usage"]["total_tokens"] == 10


def test_tokens_from_a_truncated_reply_are_charged_against_the_budget(tmp_path):
    from fig.agent import MutationAgent
    from fig.implementation import implement

    workspace, blocked = agent_workspace(tmp_path)
    provider, _ = truncating_provider(blocked, 6000)
    agent = MutationAgent(provider, CheckRunner(backend="local"), max_steps=3, max_tokens=5000)
    with pytest.raises(RuntimeError, match="budget exhausted"):  # Not the IncompleteResponse itself.
        implement(workspace, agent)
    assert provider.calls == 1  # The truncated call alone spent the whole budget.


def test_probe_trace_schema_must_declare_actor_identity():
    import pytest

    from fig.agent import require_actor_identity
    from fig.evaluators.traces import trace_schema

    assert set(require_actor_identity(trace_schema())) == {"decisions", "other_actions"}
    receipt = {"type": "object", "properties": {"actor": {"type": "integer"}, "action": {}}}
    good = {"type": "object", "properties": {"events": {"type": "array", "items": receipt}}}
    assert require_actor_identity(good) == ["events"]
    constant = {"type": "object", "properties": {"actor": {"type": "integer"}, "events": {
        "type": "array", "items": {"type": "object", "properties": {"actor": {"const": 0}}}}}}
    with pytest.raises(ValueError, match="per-action receipts"):
        require_actor_identity(constant)
    with pytest.raises(ValueError, match="per-action receipts"):
        require_actor_identity({"type": "object", "properties": {"actor": {"type": "integer"},
                                                                 "transition": {"type": "object"}}})


def test_pilot_spreads_over_distinct_games():
    from fig.implementation_suite import pilot_selection

    jobs = [{'key': k, 'opportunity': {'game': g}} for k, g in
            [('a/1', 'avalon'), ('b/1', 'avalon'), ('c/1', 'avalon'), ('a/2', 'chess'), ('b/2', 'poker')]]
    assert [j['key'] for j in pilot_selection(jobs, 4)] == ['a/1', 'a/2', 'b/2', 'b/1']
    assert [j['key'] for j in pilot_selection(jobs, 9)] == ['a/1', 'a/2', 'b/2', 'b/1', 'c/1']
