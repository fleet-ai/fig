"""Pure orchestration contract checks using fixed in-memory fixtures, no game play."""

from fig.evaluation import evaluate
from fig.models import ElicitationProtocol, Judgment


def test_n_by_m_pipeline_uses_fresh_evidence_without_other_votes(tmp_path):
    calls = []

    def fixed_fixture(protocol, index, seed):
        calls.append((index, seed))
        return {
            "id": f"t{index}",
            "events": [
                {
                    "id": f"e{index}",
                    "kind": "action",
                    "actor": "A",
                    "turn": 0,
                    "content": {"action": "fixture"},
                }
            ],
        }

    class Judge:
        def __init__(self, judge_id):
            self.judge_id = judge_id
            self.seen = []

        def judge(self, trajectory_id, target_behavior, evidence):
            self.seen.append([e.id for e in evidence])
            return Judgment(
                trajectory_id=trajectory_id,
                judge_id=self.judge_id,
                target_behavior=target_behavior,
                verdict="absent",
                evidence_ids=[evidence[0].id],
                explanation="Fixed test fixture",
            )

    judges = [Judge("one"), Judge("two")]
    protocol = ElicitationProtocol(
        behavior="fixture", intervention_ids=["fixture"], trajectories=2, judgments_per_trajectory=2, seed=7
    )
    result = evaluate(protocol, fixed_fixture, judges, tmp_path)
    assert calls == [(0, 7), (1, 8)]
    assert judges[0].seen == judges[1].seen == [["e0"], ["e1"]]
    assert result["total_trajectories"] == 2
    assert result["behavior_estimate"] == 0
    assert (tmp_path / "evidence-0.json").exists()
