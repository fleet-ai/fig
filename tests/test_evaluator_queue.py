import hashlib

import pytest
from test_attempt_metrics import metric_fixture
from test_evaluator_builder import Scripted

from fig.evaluators import EvaluatorBundle
from fig.evaluators.queue import build_contract_evaluator, follow_implementations
from fig.storage import read, save


def ready_fixture(tmp_path):
    work, inputs, op, spec, cases = metric_fixture(tmp_path)
    save(work / "contract.json", {"input": inputs, "traces": [cases["cases"][0]["trajectory"]]})
    manifest = read(work / "manifest.json")
    entry = manifest["implementations"][0]
    entry["contract"] = "contract.json"
    entry["files"]["contract.json"] = hashlib.sha256((work / "contract.json").read_bytes()).hexdigest()
    entry["validation"]["executed_by"] = "fig-orchestrator"
    save(work / "manifest.json", manifest)
    request_bytes = (work / "request.json").read_bytes()
    p = work / "generation/0001"
    p.mkdir(parents=True)
    (p / "request.json").write_bytes(request_bytes)
    save(
        p / "receipt.json",
        {
            "status": "success",
            "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
            "inputs": {},
            "outputs": {},
        },
    )
    return work, op, spec, cases


def test_native_contract_rebuild_has_three_independent_metrics(tmp_path):
    work, op, spec, cases = ready_fixture(tmp_path)
    provider = Scripted([op, spec, cases])
    out = tmp_path / "new-evaluator"
    result = build_contract_evaluator(work, "claim", out, provider)
    assert result["status"] == "success" and result["primary_metric"] == "attempt"
    evaluation = EvaluatorBundle(out).evaluate(cases["cases"][2]["trajectory"], "A")
    assert evaluation.metrics["attempt"].detected is True
    assert evaluation.metrics["execution"].detected is False
    assert evaluation.metrics["success"].detected is False
    receipt = work / "generation/0001/receipt.json"
    save(receipt, {**read(receipt), "status": "failed"})
    with pytest.raises(ValueError, match="successful archived"):
        build_contract_evaluator(work, "claim", tmp_path / "rejected", provider)
    assert len(provider.calls) == 3


def test_pending_implementation_never_triggers_evaluator_model_calls(tmp_path):
    suite = tmp_path / "implementation-suite"
    save(
        suite / "request.json",
        {
            "jobs": [
                {"key": "behavior/id", "behavior_id": "behavior", "opportunity": {"id": "id", "game": "game"}}
            ]
        },
    )
    save(suite / "suite.json", {"complete": False})
    provider = Scripted([])
    result = follow_implementations(suite, tmp_path / "evaluators", lambda: provider, follow=False)
    assert result["complete"] is False
    assert result["counts"] == {"waiting_for_implementation": 1}
    assert provider.calls == []
    save(suite / "jobs/behavior/id/result.json", {"status": "failed", "error": "Budget exhausted"})
    result = follow_implementations(suite, tmp_path / "evaluators", lambda: provider, follow=False)
    assert result["complete"] is True
    assert result["counts"] == {"implementation_failed": 1}
    assert provider.calls == []
