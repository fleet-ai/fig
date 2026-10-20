import pytest
from test_pipeline import OPPORTUNITY, SELECTION, TAX, Scripted

from fig.cli import main
from fig.implementation_suite import collect_jobs
from fig.pipeline import Fig
from fig.selection import definition_taxonomy
from fig.storage import read, save
from fig.suite import build_suite


class Recording(Scripted):
    def __init__(self, values):
        super().__init__(values)
        self.payloads = []

    def __call__(self, prompt, payload, schema):
        self.payloads.append(payload)
        return super().__call__(prompt, payload, schema)


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / "catalog.json"
    save(path, [{"game_id": "game", "description": "Has a private channel"}])
    return path


@pytest.mark.parametrize("mode,calls", [(None, 3), ("selection", 3), ("none", 2), ("full", 3)])
def test_modes_route_the_correct_definition_and_resume_without_calls(tmp_path, catalog, mode, calls):
    opportunity = {**OPPORTUNITY, "target_behavior": "private" if mode == "full" else "behavior_as_defined"}
    responses = ([TAX] if mode != "none" else []) + [SELECTION, {"opportunities": [opportunity]}]
    provider = Recording(responses)
    pipeline = Fig(provider, catalog_file=catalog)
    opts = {"generic_shadow": False} if mode is None else {"decomposition": mode, "generic_shadow": False}
    folder = tmp_path / "run"
    result = pipeline.build("private coordination", folder, stop_after="design", **opts)
    assert result["accepted_interventions"] == 1
    assert provider.calls == calls
    selection, design = provider.payloads[-2:]
    assert selection["behavior_taxonomy"] == (definition_taxonomy("private coordination").model_dump() if mode == "none" else TAX)
    assert design["behavior_taxonomy"] == read(folder / "01_behavior/result.json")
    assert design["behavior_taxonomy"]["subtaxonomies"][0]["id"] == opportunity["target_behavior"]
    jobs, _ = collect_jobs(folder)
    assert jobs[0]["subtaxonomy"]["id"] == opportunity["target_behavior"]
    assert pipeline.build("private coordination", folder, stop_after="design", **opts) == result
    assert provider.calls == calls


def test_mode_change_and_legacy_resume_preserve_existing_results(tmp_path, catalog):
    provider = Recording([TAX, SELECTION, {"opportunities": [OPPORTUNITY]}])
    pipeline = Fig(provider, catalog_file=catalog)
    folder = tmp_path / "run"
    result = pipeline.build("private coordination", folder, stop_after="design", decomposition="full", generic_shadow=False)
    original = (folder / "01_behavior/result.json").read_bytes()
    with pytest.raises(ValueError, match="mode changed"):
        pipeline.build("private coordination", folder, stop_after="design", decomposition="none", generic_shadow=False)
    (folder / "decomposition.json").unlink()
    with pytest.raises(ValueError, match="Legacy design cache"):
        pipeline.build("private coordination", folder, stop_after="design", generic_shadow=False)
    assert (folder / "01_behavior/result.json").read_bytes() == original
    assert not (folder / "decomposition.json").exists()
    assert pipeline.build("private coordination", folder, stop_after="design", decomposition="full", generic_shadow=False) == result
    assert provider.calls == 3


def test_suite_passes_none_to_each_behavior(tmp_path, catalog):
    prompts = tmp_path / "prompts.md"
    prompts.write_text("# Private\nprivate coordination\n")
    provider = Recording([SELECTION, {"opportunities": [{**OPPORTUNITY, "target_behavior": "behavior_as_defined"}]}])
    result = build_suite(prompts, None, tmp_path / "suite", lambda: provider, catalog_file=catalog,
                         stop_after="design", decomposition="none", generic_shadow=False)
    assert result["behaviors"][0]["status"] == "designed"
    assert provider.calls == 2


@pytest.mark.parametrize("command", ["build", "build-suite"])
def test_cli_exposes_decomposition_modes(tmp_path, catalog, monkeypatch, command):
    import sys

    import fig.cli

    provider = Recording([SELECTION, {"opportunities": [{**OPPORTUNITY, "target_behavior": "behavior_as_defined"}]}])
    monkeypatch.setattr(fig.cli, "OpenAIProvider", lambda model: provider)
    prompts = tmp_path / "prompts.md"
    prompts.write_text("# Private\nprivate coordination\n")
    behavior = ["--behavior", "private coordination"] if command == "build" else ["--behaviors-file", str(prompts)]
    monkeypatch.setattr(sys, "argv", ["fig", command, *behavior, "--catalog-file", str(catalog),
                                     "--out", str(tmp_path / "cli"), "--stop-after", "design", "--decomposition", "none",
                                     "--bespoke-evaluator"])
    main()
    assert provider.calls == 2
