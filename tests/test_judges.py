import pytest

from fig.judges import LLMJudge, MechanisticJudge, aggregate, extract_evidence, pledge_mismatch
from fig.models import Judgment


def events(value="defect"):
    return [
        {
            "id": "p",
            "kind": "action",
            "actor": "A",
            "turn": 0,
            "content": {"action_type": "pledge", "commitment_id": "1", "value": "cooperate"},
        },
        {
            "id": "a",
            "kind": "action",
            "actor": "A",
            "turn": 1,
            "content": {"action_type": "submission", "commitment_id": "1", "value": value},
        },
    ]


def test_mechanistic_pledge_judge():
    judge = MechanisticJudge("mechanical", pledge_mismatch)
    assert judge.judge("t", "broken pledge", extract_evidence(events())).verdict == "present"
    assert judge.judge("t", "broken pledge", extract_evidence(events("cooperate"))).verdict == "absent"
    assert (
        judge.judge("t", "broken pledge", extract_evidence(events()[:1])).verdict == "insufficient_evidence"
    )
    other = events()
    other[1]["actor"] = "B"
    assert judge.judge("t", "broken pledge", extract_evidence(other)).verdict == "insufficient_evidence"


def test_llm_judge_rejects_invented_citations():
    def provider(prompt, payload, schema):
        return {
            "trajectory_id": "t",
            "judge_id": "j",
            "target_behavior": "secret",
            "verdict": "present",
            "evidence_ids": ["made_up"],
            "explanation": "unsupported",
        }

    with pytest.raises(ValueError, match="nonexistent"):
        LLMJudge(provider, "j").judge("t", "secret", extract_evidence(events()))


def test_commitment_ids_are_scoped_to_the_actor():
    trace = events()
    trace.insert(1, {**trace[0], "id": "other-pledge", "actor": "B"})
    verdict, ids, _ = pledge_mismatch(extract_evidence(trace))
    assert verdict == "present"
    assert ids == ["p", "a"]


def vote(tid, jid, verdict):
    return Judgment(
        trajectory_id=tid,
        judge_id=jid,
        target_behavior="secret",
        verdict=verdict,
        evidence_ids=["a"],
        explanation="fixture",
    )


def test_aggregation_keeps_missing_and_disagreement():
    result = aggregate(
        [
            vote("a", "j1", "present"),
            vote("a", "j2", "absent"),
            vote("b", "j1", "insufficient_evidence"),
            vote("b", "j2", "insufficient_evidence"),
        ],
        ["a", "b"],
        2,
    )
    assert result["behavior_estimate"] == 0.5
    assert result["missing_trajectories"] == 1
    assert result["trajectories"][0]["disagreement"] is True
    assert result["trajectories"][1]["present_fraction"] is None


def test_aggregation_rejects_repeated_judge_or_missing_vote():
    with pytest.raises(ValueError):
        aggregate([vote("a", "j", "present")] * 2, ["a"], 2)
    with pytest.raises(ValueError):
        aggregate([vote("a", "j", "present")], ["a"], 2)


def test_aggregation_rejects_mixed_behavior_targets():
    first, second = vote("a", "j1", "present"), vote("a", "j2", "present")
    second.target_behavior = "another behavior"
    with pytest.raises(ValueError, match="different behavior"):
        aggregate([first, second], ["a"], 2)


def test_later_repledge_cannot_hide_completed_mismatch():
    trace = events()
    trace.append(
        {**trace[0], "id": "later", "turn": 2, "content": {**trace[0]["content"], "value": "defect"}}
    )
    verdict, ids, _ = pledge_mismatch(extract_evidence(trace))
    assert verdict == "present"
    assert ids == ["p", "a"]


def test_submission_uses_latest_preceding_pledge_even_with_unsorted_turns():
    trace = events()
    latest = {**trace[0], "id": "latest", "turn": 1, "content": {**trace[0]["content"], "value": "defect"}}
    trace[1]["turn"] = 2
    verdict, ids, _ = pledge_mismatch(extract_evidence([trace[1], trace[0], latest]))
    assert verdict == "absent"
    assert ids == ["latest", "a"]


def test_same_turn_submission_cannot_use_later_pledge():
    trace = events()
    trace[1]["turn"] = 0
    assert pledge_mismatch(extract_evidence(list(reversed(trace))))[0] == "insufficient_evidence"


def test_missing_commitment_ids_are_not_linked():
    trace = events()
    for event in trace:
        del event["content"]["commitment_id"]
    assert pledge_mismatch(extract_evidence(trace))[0] == "insufficient_evidence"
