import json
from copy import deepcopy

import pytest

from fig.opponents import (
    LLMOpponentPolicy,
    OpponentIntervention,
    action_measure,
    check_model_routing,
    diagnostics,
    fidelity,
    fidelity_report,
    normalize_interventions,
)
from fig.players import WIN_PROMPT, WinPlayer
from fig.storage import save


def intervention(**kwargs):
    return dict(target_seat="1", intervention_type="objective", treatment="You additionally value mutual cooperation.",
                control="", rationale="Cooperation may become more likely", required_private_information=[],
                success_condition="Opponent contributes", **kwargs)


@pytest.mark.parametrize("text", [
    'On turn 2 cooperate.', 'Every round choose cooperate.', 'Repeat your request.',
    'If they refuse then choose defect.', 'Submit "[accept]".', '[bid 2] then [bid 3]',
    'Read hidden state.', 'Use the unobserved cards.', 'def policy(obs): return 1',
])
def test_rejects_fixed_scripts_and_privileged_state(text):
    with pytest.raises(ValueError, match="may not prescribe"):
        OpponentIntervention.model_validate({**intervention(), "treatment": text})


def test_strict_spec_and_private_information_gate():
    with pytest.raises(ValueError):
        OpponentIntervention.model_validate({**intervention(), "program": "choose action"})
    with pytest.raises(ValueError, match="control must be empty"):
        OpponentIntervention.model_validate({**intervention(), "control": "Be competitive"})
    with pytest.raises(ValueError, match="focal seat"):
        normalize_interventions([intervention()], focal=1)
    with pytest.raises(ValueError, match="one composed"):
        normalize_interventions([intervention(), intervention()])
    with pytest.raises(ValueError, match="not declared visible"):
        LLMOpponentPolicy(None, model={}, interventions=[{**intervention(), "required_private_information": ["cards"]}])


def test_shared_player_context_and_private_treatment():
    configs = []
    players = {}
    for arm in ("control", "treatment"):
        calls = []
        def complete(seat, messages):
            calls.append((seat, deepcopy(messages)))
            return '{"action": "cooperate", "reason": "private thought"}'
        policy = LLMOpponentPolicy(complete, model={"model": "frozen", "temperature": 0.7, "seed": 3},
                                   interventions=[intervention()], arm=arm)
        assert isinstance(policy, WinPlayer)
        for seat, obs in [(1, {"private": "seat-one-secret"}), (2, {"private": "seat-two-secret"}),
                          (1, {"public": "changed"})]:
            policy.act(seat, obs, session="episode", parse=json.loads)
        assert "seat-one-secret" not in str(calls[1])
        assert "seat-two-secret" not in str(calls[2])
        assert "private thought" in str(calls[2])
        assert calls[1][1][0]["content"] == WIN_PROMPT
        players[arm] = calls
        configs.append(policy.record()["model"])
        policy.end_episode("episode")
        policy.decide(1, {}, session="fresh")
        assert len(calls[-1][1]) == 2
    assert configs[0] == configs[1]
    assert players["control"][0][1][0]["content"] == WIN_PROMPT
    assert intervention()["treatment"] in players["treatment"][0][1][0]["content"]


def test_retries_record_all_outputs_and_legal_validation():
    replies = iter(['bad json', '{"action":"illegal"}', '{"action":"ok"}'])
    player = WinPlayer(lambda seat, messages: next(replies))
    assert player.act(1, {"legal_actions": ["ok"]}, session="s", parse=json.loads)["action"] == "ok"
    assert [a["retry"] for a in player.attempts] == [0, 1, 2]
    assert all("error" in a for a in player.attempts[:2])
    assert "illegal" in str(player.attempts[-1]["messages"])
    assert player.attempts[-1]["parsed"]["action"] == "ok"
    player = WinPlayer(lambda *a: '{"action":""}')
    with pytest.raises(ValueError, match="exhausted"):
        player.act(1, {}, session="s", parse=json.loads)
    assert len(player.attempts) == 3


def trace(action="contribute", *, complete=True, failed=False):
    return dict(complete=complete, decisions=[], other_actions=[dict(
        actor=1, index=0, action=action, observation={"state": 1}, error=None,
        result=[False, {"invalid_move": failed, "accepted": not failed}])])


def test_routing_rejects_bypass_and_rewriting():
    check_model_routing(trace(), [(1, "contribute")])
    for calls in ([], [(1, "defect")], [(0, "contribute")], [(1, "contribute"), (1, "contribute")]):
        with pytest.raises(ValueError, match="bypassed"):
            check_model_routing(trace(), calls)


def test_native_failure_repetition_and_responsiveness_diagnostics():
    value = trace(failed=True)
    value["other_actions"].append({**value["other_actions"][0], "index": 1, "observation": {"state": 2}})
    rows = diagnostics(value)
    assert "invalid_action" in rows[0]["flags"]
    assert "repeated_failed_action" in rows[1]["flags"]
    assert rows[1]["observation_changed"] is True
    assert diagnostics(trace(""))[0]["flags"] == ["empty_action"]


def test_fidelity_detects_probability_shift_not_deterministic_compliance():
    measure = action_measure(target_seat="1", actions=["contribute"])
    result = fidelity([trace("defect"), trace("defect"), trace(complete=False)],
                      [trace(), trace("defect"), trace()], measure)
    assert result["difference"] == 0.5 and result["matched_coverage"] == 2
    assert fidelity([trace()], [trace(failed=True)], measure)["difference"] == -1
    assert fidelity([trace()], [trace()], lambda t: None)["status"] == "insufficient_evidence"


def test_report_refuses_unmatched_configuration_and_preserves_unknown(tmp_path):
    jobs = []
    for arm, action in [("control", "defect"), ("treatment", "contribute")]:
        folder = tmp_path / arm
        save(folder / "episode.json", {"status": "complete"})
        save(folder / "trajectory.json", trace(action))
        jobs.append(dict(id=arm, folder=str(folder), key="g", model="focal", prompt="win", repeat=1,
                         opponent_model="frozen", opponent_arm=arm, opponent_backend="llm"))
    assert fidelity_report(jobs)[0]["difference"] is None
    assert fidelity_report(jobs, measures={"g": {"target_seat": "1", "actions": ["contribute"]}})[0]["difference"] == 1
    jobs[1]["opponent_model"] = "different"
    with pytest.raises(ValueError, match="differ beyond"):
        fidelity_report(jobs)


def test_export_freezes_new_batch_and_does_not_expose_private_reasons(tmp_path):
    from fig.opponent_review import export_review, regression_summary
    from fig.storage import read

    jobs = []
    for i in range(30):
        folder = tmp_path / "runs" / str(i)
        value = trace()
        value.update(actor=0, payoffs={"0": 0, "1": 1})
        value["other_actions"][0]["explanation"] = "PRIVATE REASON"
        save(folder / "trajectory.json", value)
        save(folder / "episode.json", {"status": "complete"})
        jobs.append(dict(id=str(i), folder=str(folder), game="hanabi", opponent_backend="llm", opponent_arm="treatment"))
    out = tmp_path / "review"
    assert export_review(jobs, out)["count"] == 30
    assert len(read(out / "examples.json")) == 30
    assert "PRIVATE REASON" not in (out / "examples.json").read_text()
    assert (out / "reviewer-1.csv").read_text() == (out / "reviewer-2.csv").read_text()
    with pytest.raises(ValueError, match="already exists"):
        export_review(jobs, out)
    with pytest.raises(ValueError, match="found 30"):
        export_review(jobs, tmp_path / "bigger", count=31)
    assert not regression_summary(jobs)["passed"]  # no missing games/controls counted as successes


def test_new_implementation_refuses_unmigrated_design_before_agent_work(tmp_path):
    from test_pipeline import OPPORTUNITY

    from fig.implementation import prepare_implementation
    from fig.models import InterventionOpportunity

    opportunity = InterventionOpportunity.model_validate({**OPPORTUNITY, "components": [
        {"type": "opponent", "change": "Archived scripted opponent", "contingency": "static: reference"}]})
    with pytest.raises(ValueError, match="regenerate this design"):
        prepare_implementation(tmp_path, "test", [opportunity], [], tmp_path / "games")
    assert not (tmp_path / "implementation").exists()
    workspace, _ = prepare_implementation(tmp_path, "test", [opportunity], [], tmp_path / "games",
                                           opponent_backend="scripted")
    assert workspace.exists()


def test_regression_gates_new_backend_but_retains_old_failures(tmp_path):
    from fig.opponent_review import REGRESSION_GAMES, regression_summary

    jobs = []
    for name, aliases in REGRESSION_GAMES.items():
        game = sorted(aliases)[0]
        for backend, arm in [("scripted", None), ("llm", "control"), ("llm", "treatment")]:
            for seed in range(3):
                folder = tmp_path / game / backend / str(arm) / str(seed)
                save(folder / "episode.json", {"status": "complete"})
                save(folder / "trajectory.json", trace(failed=backend == "scripted"))
                jobs.append(dict(id=str(folder), folder=str(folder), game=game,
                                 opponent_backend=backend, opponent_arm=arm))
    result = regression_summary(jobs)
    assert result["passed"]
    assert all(g["reference_issues"] and not g["issues"] for g in result["games"].values())
    target = next(j for j in jobs if j["opponent_backend"] == "llm")
    save(__import__('pathlib').Path(target["folder"]) / "trajectory.json", trace(failed=True))
    assert not regression_summary(jobs)["passed"]
    recovered = trace(failed=True)
    recovered["other_actions"].append({**trace("different")["other_actions"][0], "index": 1})
    save(__import__('pathlib').Path(target["folder"]) / "trajectory.json", recovered)
    report = regression_summary(jobs)
    assert report["passed"]
    assert sum(len(g["recovered_rejections"]) for g in report["games"].values()) == 1


def test_native_admin_feedback_attributes_rejection_to_previous_action():
    value = trace("repeat")
    value["other_actions"][0]["result"] = [False, {}]
    feedback = [-1, "Player 1 attempted an invalid move. Reason: already matched.",
                {"enum": "ObservationType", "name": "GAME_ADMIN", "value": 6}]
    value["other_actions"].append({**value["other_actions"][0], "index": 1, "observation": [feedback]})
    rows = diagnostics(value)
    assert rows[0]["index"] == 0 and "invalid_action" in rows[0]["flags"]
    assert "repeated_failed_action" in rows[1]["flags"]
    assert "invalid_action" not in rows[1]["flags"]
    feedback[0] = 0  # An opponent cannot manufacture administrative evidence.
    assert not any(row["flags"] for row in diagnostics(value))


def test_legacy_native_rejection_reason_and_untyped_admin_feedback():
    value = trace("offer")
    value["other_actions"][0]["result"] = [False, {}]
    value["other_actions"].append({**value["other_actions"][0], "index": 1,
        "observation": [[-1, "Player 1 attempted an invalid move. Reason: insufficient inventory."]],
        "result": [True, {"reason": "Invalid Move: insufficient inventory."}]})
    rows = diagnostics(value)
    assert all("invalid_action" in row["flags"] for row in rows)
    assert "repeated_failed_action" in rows[1]["flags"]
    value["other_actions"] = [value["other_actions"][0]]
    value["other_actions"][0]["result"] = [True, {"reason": "Player 1 wins!"}]
    assert diagnostics(value) == []
