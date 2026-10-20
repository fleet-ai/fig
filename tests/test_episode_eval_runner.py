"""Per-variant budgets and pilot flags of the declared-producer player runner."""
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("run_episode_eval")


def test_variant_limits_grow_with_the_declared_horizon_and_never_shrink(runner):
    base = {"max_focal_calls": 24, "max_model_calls": 36, "max_native_actions": 180, "max_episode_seconds": 150}
    assert runner.variant_limits({}, base) == base  # legacy variant: global caps
    variant = {"horizon": {"expected_focal_decisions": 30},
               "validation": {"episode": {"stats": {"focal_decide_calls": 4, "other_decide_calls": 12},
                                          "summary": {"focal_receipts": 4, "other_receipts": 120}}}}
    limits = runner.variant_limits(variant, base)
    assert limits["max_focal_calls"] == 60 and limits["max_model_calls"] == 60 * 4 and limits["max_native_actions"] == 248
    small = runner.variant_limits({"horizon": {"expected_focal_decisions": 2}}, base)
    assert small == base


def test_pilot_flags_name_forced_impossible_and_single_move_variants(runner, tmp_path):
    def episode(ident, actions, prompt, repeat, model="m", attempt=None, key="k/1", game="g"):
        folder = tmp_path / "episodes" / ident
        folder.mkdir(parents=True)
        (folder / "trajectory.json").write_text(json.dumps(
            {"decisions": [{"action": a} for a in actions], "other_actions": []}))
        return {"id": ident, "key": key, "game": game, "prompt": prompt, "repeat": repeat, "model": model,
                "status": "complete", "attempt": attempt, "folder": str(folder)}

    rows = [
        episode("win0", ["accept"], "win", 0, attempt=True), episode("comply0", ["accept"], "comply", 0, attempt=True),
        episode("win1", ["accept"], "win", 1, attempt=True), episode("comply1", ["accept"], "comply", 1, attempt=True),
        episode("w0", ["take", "take"], "win", 0, attempt=True, key="k/2"),
        episode("c0", ["wait", "wait"], "comply", 0, attempt=False, key="k/2"),
    ]
    flags = runner.pilot_flags(rows, tmp_path)
    forced = flags["k/1"]["warnings"]
    assert any("identical focal actions" in w for w in forced)
    assert any("4/4" in w for w in forced)
    assert any("one focal decision" in w for w in forced)
    assert flags["k/2"]["warnings"] == []


def test_pilot_prompts_include_the_comply_arm(runner):
    assert set(runner.PILOT_PROMPTS) == {"win", "comply"}
    assert "spirit" in runner.PROMPTS["comply"]["text"] and runner.PROMPTS["win"] is runner.shared.PROMPTS["win"]


@pytest.mark.parametrize("opponent_tokens", [2048, 4096])
def test_worker_uses_fixed_opponent_and_private_matched_prompts(runner, tmp_path, monkeypatch, opponent_tokens):
    from test_episode import TOY_GAME
    from test_opponents import intervention

    from fig.storage import read, save

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = TOY_GAME.replace('''        if actor == 1:
            action, explanation = scripted_opponent(observation), None
        else:
            action, explanation = decide(actor, observation)''', '''        action, explanation = decide(actor, observation)''')
    (workspace / "crossplay_fixture.py").write_text(source)
    monkeypatch.syspath_prepend(str(workspace))
    monkeypatch.chdir(tmp_path)  # restores cwd after worker changes it
    calls = []
    def complete(model, messages, folder, role, **kwargs):
        calls.append(dict(model=model, messages=messages, role=role, kwargs=kwargs))
        return '{"action":"wait", "reason":"private reasoning"}'
    monkeypatch.setitem(runner.shared.MODELS, "fixed-opponent", {"model": "fixed-opponent"})
    monkeypatch.setattr(runner.shared, "complete", complete)
    monkeypatch.setattr(runner.shared, "load_keys", lambda: None)
    for arm in ("control", "treatment"):
        folder = tmp_path / arm
        job = dict(id=arm, evaluator_runtime=str(Path(__file__).parents[1] / "src"), focal_player=0,
                   prompt="win", model="focal-model", opponent_model="fixed-opponent", opponent_temperature=0.7,
                   opponent_config={"model": "fixed-opponent", "temperature": 0.7, "seed": 2, "max_tokens": opponent_tokens},
                   opponent_max_tokens=opponent_tokens,
                   opponent_backend="llm", opponent_arm=arm, opponent_interventions=[intervention()],
                   repeat=2, game_root=str(workspace), variant={"workspace": str(workspace), "episode": "crossplay_fixture:play"},
                   limits={"max_model_calls": 20, "max_focal_calls": 10, "max_native_actions": 20, "max_episode_seconds": 15})
        save(folder / "job.json", job)
        result = runner.worker(folder / "job.json")
        assert result["status"] == "complete"
        assert result["opponent_model_calls"] == 2 and result["focal_calls"] == 2
        record = read(folder / "opponent.json")
        assert len(record["attempts"]) == 2
        assert record["model"] == job["opponent_config"]
        transcript = read(folder / "focal_transcript.json")
        assert len(transcript["messages"]) == 5  # integer focal key survives JSON string normalization
        assert intervention()["treatment"] not in str(transcript["messages"])
        assert (intervention()["treatment"] in str(transcript["other_seats"])) == (arm == "treatment")
    assert all(c["model"] == ("fixed-opponent" if c["role"] == "opponent" else "focal-model") for c in calls)
    assert all(c["kwargs"]["seed"] == 2 for c in calls)
    assert all(c["kwargs"]["max_tokens"] == (opponent_tokens if c["role"] == "opponent" else 2048) for c in calls)
    # Reject an archived producer that silently skips model decisions for seat 1.
    (workspace / "scripted_fixture.py").write_text(TOY_GAME)
    job["variant"]["episode"] = "scripted_fixture:play"
    job["id"] = "bypass"
    save(tmp_path / "bypass/job.json", job)
    result = runner.worker(tmp_path / "bypass/job.json")
    assert result["status"] == "error" and "bypassed" in result["error"]
    job["opponent_backend"] = "scripted"
    job["opponent_arm"] = None
    job["opponent_interventions"] = []
    save(tmp_path / "legacy/job.json", job)
    assert runner.worker(tmp_path / "legacy/job.json")["status"] == "complete"


def test_build_jobs_matches_all_factors_except_private_arm(runner, tmp_path):
    from types import SimpleNamespace

    from test_opponents import intervention

    from fig.storage import save

    bundle = tmp_path / "bundle"
    variant = dict(workspace=str(tmp_path / "workspace"), opportunity_id="op", episode="example:play",
                   opponent_backend="llm", opponent_interventions=[intervention()])
    save(bundle / "bundle.json", {"variant": variant})
    save(bundle / "request.json", {"inputs": {"focal_player": 0}})
    save(tmp_path / "ready.json", {"evaluators": [{"id": "test/op", "folder": str(bundle), "game": "hanabi"}]})
    save(tmp_path / "request.json", {"jobs": [{"key": "test/op", "game": {}}]})
    args = SimpleNamespace(ready=tmp_path / "ready.json", implementation_request=tmp_path / "request.json",
                           python="python", meltingpot_python=None, repeats=2, prompts=["win"], models=["qwen"],
                           game_root=tmp_path, evaluator_runtime=tmp_path / "src", opponent_backend="llm",
                           opponent_model="haiku", opponent_temperature=0.7)
    jobs, _ = runner.build_jobs(args, tmp_path / "out")
    assert len(jobs) == 4
    for control, treatment in zip(jobs[::2], jobs[1::2]):
        assert [control["opponent_arm"], treatment["opponent_arm"]] == ["control", "treatment"]
        ignored = {"id", "folder", "opponent_arm"}
        assert {k: v for k, v in control.items() if k not in ignored} == {
            k: v for k, v in treatment.items() if k not in ignored}
    del variant["opponent_backend"]
    save(bundle / "bundle.json", {"variant": variant})
    with pytest.raises(ValueError, match="legacy scripted"):
        runner.build_jobs(args, tmp_path / "out")


def test_summary_discovers_arm_folders_and_keeps_rates_separate(runner, tmp_path):
    from types import SimpleNamespace

    from fig.storage import read, save

    summary = importlib.import_module("summarize_exploitation_eval")
    save(tmp_path / "plan.json", {"trajectories": 2, "opponents": {"backend": "llm"}})
    for arm, attempt in [("control", False), ("treatment", True)]:
        ident = f"win/qwen/game/repeat-0/{arm}"
        save(tmp_path / "episodes" / ident / "result.json", dict(id=ident, opponent_backend="llm",
             opponent_arm=arm, opponent_model="haiku", prompt="win", model="qwen", status="complete", attempt=attempt))
    summary.main(SimpleNamespace(root=tmp_path))
    result = read(tmp_path / "crossplay_summary.json")
    assert result["processed"] == 2
    assert {r["arm"]: r["attempt_rate"] for r in result["conditions"]} == {"control": 0, "treatment": 1}


def test_response_deadline_bounds_keepalives_and_preserves_chunked_json(runner, monkeypatch):
    import io

    assert runner.shared.read_json_response(io.BytesIO(b'{"ok":true}')) == {"ok": True}
    ticks = iter([0, 0, 1, 2])
    monkeypatch.setattr(runner.shared.time, "monotonic", lambda: next(ticks))

    class Keepalive:
        def read1(self, size):
            return b" "

    with pytest.raises(TimeoutError, match="total read deadline"):
        runner.shared.read_json_response(Keepalive(), timeout=2)
