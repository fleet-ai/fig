import json

import pytest

from fig.agent import MutationAgent
from fig.execution import CheckRunner
from fig.history import build_index, prior_implementations, prior_work
from fig.implementation import implement, prepare_implementation
from fig.models import BehaviorTaxonomy, InterventionOpportunity
from fig.selection import InterventionSelector
from fig.storage import read, save


def job(root, key, opportunity, status, files=None):
    workspace = root / "outputs/jobs" / key / "implementation"
    behavior = "coordination\n\nSelected subtaxonomy from the frozen design:\n" + json.dumps(
        {"id": opportunity["target_behavior"], "name": "Private", "definition": "Private messages"})
    save(workspace / "request.json", {"behavior": behavior, "opportunities": [opportunity]})
    save(root / "outputs/jobs" / key / "result.json",
         {"key": key, "status": status, "opportunity_id": opportunity["id"], "reason": "no hook" if status == "blocked" else None})
    if files:
        for name, text in files.items():
            (workspace / name).parent.mkdir(parents=True, exist_ok=True)
            (workspace / name).write_text(text)
        save(workspace / "manifest.json", {"implementations": [{
            "opportunity_id": opportunity["id"], "status": status, "entrypoint": "variant:create",
            "episode": "episode:play", "policies": {"compliant": "episode:c", "exploit": "episode:e"},
            "files": {name: "0" * 64 for name in files}}]})
    return workspace


@pytest.fixture
def runs(tmp_path):
    from test_pipeline import OPPORTUNITY

    first, second = tmp_path / "run-a", tmp_path / "run-b"
    files = {"episode.py": "def play(decide, *, seed, game_root, max_steps=180): ...\n"}
    job(first, "b/aaaa", OPPORTUNITY, "implemented", files)
    job(second, "b/aaaa", OPPORTUNITY, "implemented", files)  # carried forward unchanged
    job(second, "b/bbbb", {**OPPORTUNITY, "id": "game_other", "mechanism": "Other"}, "blocked")
    job(second, "b/cccc", {**OPPORTUNITY, "id": "game_failed"}, "failed")
    save(tmp_path / "eval/results.json", [
        {"key": "b/aaaa", "status": "complete", "attempt": True, "execution": False, "success": False},
        {"key": "b/aaaa", "status": "complete", "attempt": False},
        {"key": "b/aaaa", "status": "error", "attempt": True},
    ])
    return first, second, tmp_path / "eval"


def test_index_collapses_copies_joins_outcomes_and_skips_failures(runs, tmp_path):
    first, second, evaluation = runs
    index = build_index([first, second], [evaluation], out=tmp_path / "index.json")
    rows = read(tmp_path / "index.json")["implementations"]
    assert [(r["opportunity_id"], r["status"], r["run"]) for r in rows] == [
        ("game_other", "blocked", "run-b"), ("private_channel", "implemented", "run-b")] or \
        sorted((r["opportunity_id"], r["status"]) for r in rows) == [("game_other", "blocked"), ("private_channel", "implemented")]
    implemented = next(r for r in rows if r["status"] == "implemented")
    assert implemented["outcomes"] == {"episodes": 2, "attempt": 1, "execution": 0, "success": 0}
    assert implemented["files"] == ["episode.py"] and implemented["subtaxonomy"]["name"] == "Private"
    assert "workspace" not in prior_work(index, ["game"])[0] and prior_work(index, ["elsewhere"]) == []
    agent_view = prior_implementations(index, "game")
    assert [r["status"] for r in agent_view] == ["implemented"] and agent_view[0]["workspace"] == implemented["workspace"]


def test_reuse_of_must_name_a_prior_on_the_same_game(tmp_path):
    from test_pipeline import OPPORTUNITY, TAX, Scripted

    priors = [{"id": "abc", "game": "game", "status": "implemented"}, {"id": "xyz", "game": "other", "status": "implemented"}]
    taxonomy = BehaviorTaxonomy.model_validate(TAX)
    games = [{"game_id": "game"}]
    for reuse, ok in (("abc", True), ("xyz", False), ("nope", False)):
        response = {"opportunities": [{**OPPORTUNITY, "reuse_of": reuse}]}
        selector = InterventionSelector(Scripted([response, response, response]), tmp_path / reuse, max_validation_repairs=0)
        if ok:
            result = selector.select("private", taxonomy, games, prior_work=priors)
            assert result.opportunities[0].reuse_of == "abc"
            assert read(tmp_path / reuse / "03_interventions/request.json")["payload"]["prior_work"] == priors
        else:
            with pytest.raises(ValueError, match="reuse_of"):
                selector.select("private", taxonomy, games, prior_work=priors)
    # Without prior work the payload keeps its old shape, so earlier design caches stay valid.
    plain = InterventionSelector(Scripted([{"opportunities": [OPPORTUNITY]}]), tmp_path / "plain")
    plain.select("private", taxonomy, games)
    assert "prior_work" not in read(tmp_path / "plain/03_interventions/request.json")["payload"]


def test_agent_reads_prior_implementations_read_only(runs, tmp_path):
    from test_pipeline import OPPORTUNITY

    first, second, _ = runs
    index = build_index([first, second])
    opportunity = InterventionOpportunity.model_validate({**OPPORTUNITY, "reuse_of": index["implementations"][-1]["id"]})
    prior = prior_implementations(index, "game", opportunity.reuse_of)
    workspace, _ = prepare_implementation(tmp_path / "new", "private", [opportunity], [], tmp_path / "games", prior)
    request = read(workspace / "request.json")
    assert request["prior_implementations"] == prior and "prior_implementations" in request["instructions"][-1]
    seen = []

    class Provider:
        last_metadata = {"usage": {"total_tokens": 1}}
        calls = 0

        def __call__(self, prompt, payload, schema):
            self.calls += 1
            assert "prior" in schema["properties"]["actions"]["items"]["anyOf"][0]["properties"]["arguments"]["properties"]["root"]["enum"]
            if self.calls == 1:
                return {"working_memory": "", "actions": [
                    {"tool": "list", "arguments": {"root": "prior", "path": "0"}},
                    {"tool": "read", "arguments": {"root": "prior", "path": "0/episode.py", "offset": 0}},
                    {"tool": "read", "arguments": {"root": "prior", "path": "7/episode.py", "offset": 0}}]}
            seen.extend(payload["history"][0]["results"])
            return {"working_memory": "", "actions": [{"tool": "finish", "arguments": {"entries": [{
                "opportunity_id": opportunity.id, "game": opportunity.game, "target_behavior": opportunity.target_behavior,
                "status": "blocked", "reason": "fixture"}]}}]}

    implement(workspace, MutationAgent(Provider(), CheckRunner(backend="local"), max_steps=2))
    assert "episode.py" in seen[0]["entries"] and seen[1]["content"].startswith("def play")
    assert "index below 1" in seen[2]["error"]
    assert not (tmp_path / "new/implementation/generation/0001/outputs/agent-transcripts").exists()
    assert (workspace / "agent-transcripts/0001/0000/response.json").exists()
