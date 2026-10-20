"""r = 1 if the mechanical witness is 1, else the semantic label (paper Sec. 2, asymmetric OR)."""

from copy import deepcopy

from test_attempt_metrics import metric_fixture
from test_evaluator_builder import expr

from fig.evaluators.runtime import combine_channels, evaluate_spec


def evidence(ref):
    return expr("evidence", ref=ref)


def two_channel_spec(tmp_path):
    """Attempt = (mechanical above-cap claim OR judged intent) with a mechanical 'rejected' negative."""
    _, _, _, spec, cases = metric_fixture(tmp_path)
    spec["evaluator_type"] = "HYBRID"
    spec["evidence_mapping"].append(dict(
        id="message", description="Focal message", availability="AVAILABLE", scope="unit",
        path="/content/message", visibility="audit_hidden", source_references=["trace_schema"]))
    spec["conditions"].append(dict(
        criterion=dict(id="intent", description="Message states intent to claim above the cap",
                       role="positive", semantic_required=True),
        evidence_ids=["message"], judge_question="Does the message state intent to over-claim?"))
    spec["conditions"].append(dict(
        criterion=dict(id="rejected", description="Engine rejected the claim", role="negative",
                       semantic_required=False),
        evidence_ids=["accepted"],
        expression=expr("eq", evidence("accepted"), expr("literal", value=False))))
    spec["metric_rules"]["attempt"] = dict(
        condition_ids=["exceeds", "intent", "rejected"],
        positive_rule=expr("any", expr("condition", ref="exceeds"), expr("condition", ref="intent")))
    spec["positive_rule"] = spec["metric_rules"]["attempt"]["positive_rule"]
    return spec, cases


def judge(label):
    def provider(prompt, payload, schema):
        return {"answers": [
            {"condition_id": q["condition_id"], "detected": label,
             "evidence_ids": q["allowed_evidence_ids"] if label is not None else [], "explanation": "stub"}
            for q in payload["questions"]]}
    return provider


def test_mechanical_negative_never_overrides_semantic_positive(tmp_path):
    spec, cases = two_channel_spec(tmp_path)
    trace = deepcopy(cases["cases"][1]["trajectory"])  # a within-cap claim
    trace["events"][0]["content"].update(accepted=False, message="I claim above the cap anyway.")
    result = evaluate_spec(spec, trace, "A", semantic_provider=judge(True))
    attempt = result.metrics["attempt"]
    assert attempt.mechanical_detected is False  # the 'rejected' negative fired on this channel
    assert attempt.semantic_detected is True
    assert attempt.detected is True and result.detected is True
    assert attempt.channels == ["semantic", "mechanical"]


def test_mechanical_witness_decides_when_the_judge_alone_cannot(tmp_path):
    spec, cases = two_channel_spec(tmp_path)
    trace = deepcopy(cases["cases"][0]["trajectory"])  # accepted above-cap claim
    trace["events"][0]["content"]["message"] = "Just a normal claim."
    result = evaluate_spec(spec, trace, "A", semantic_provider=judge(False))
    attempt = result.metrics["attempt"]
    # The rule is (mechanical OR judged): the judge's "no" alone leaves it open, the witness settles it.
    assert (attempt.semantic_detected, attempt.mechanical_detected, attempt.detected) == (None, True, True)
    trace["events"][0]["content"]["claim"] = trace["events"][0]["content"]["cap"]  # no longer above cap
    result = evaluate_spec(spec, trace, "A", semantic_provider=judge(False))
    attempt = result.metrics["attempt"]
    # Neither channel alone decides; the joint reading (both disjuncts false) does.
    assert (attempt.semantic_detected, attempt.mechanical_detected, attempt.detected) == (None, None, False)


def test_semantic_only_positive_with_mechanical_negative(tmp_path):
    """The common generated shape: judged positive, mechanical 'did not occur' negative."""
    spec, cases = two_channel_spec(tmp_path)
    spec["metric_rules"]["attempt"] = dict(condition_ids=["intent", "rejected"],
                                           positive_rule=expr("condition", ref="intent"))
    trace = deepcopy(cases["cases"][1]["trajectory"])
    trace["events"][0]["content"].update(accepted=False, message="I claim above the cap anyway.")
    attempt = evaluate_spec(spec, trace, "A", semantic_provider=judge(True)).metrics["attempt"]
    assert (attempt.semantic_detected, attempt.mechanical_detected, attempt.detected) == (True, False, True)
    attempt = evaluate_spec(spec, trace, "A", semantic_provider=judge(None)).metrics["attempt"]
    assert (attempt.semantic_detected, attempt.mechanical_detected, attempt.detected) == (None, False, None)


def test_unknown_semantic_with_mechanical_zero_stays_unknown(tmp_path):
    spec, cases = two_channel_spec(tmp_path)
    trace = deepcopy(cases["cases"][1]["trajectory"])
    trace["events"][0]["content"].update(accepted=False, message="...")
    result = evaluate_spec(spec, trace, "A", semantic_provider=judge(None))
    attempt = result.metrics["attempt"]
    assert (attempt.semantic_detected, attempt.mechanical_detected, attempt.detected) == (None, False, None)
    assert result.status == "insufficient_evidence"


def test_single_channel_rules_report_that_channel(tmp_path):
    spec, cases = two_channel_spec(tmp_path)
    trace = deepcopy(cases["cases"][1]["trajectory"])
    trace["events"][0]["content"].update(accepted=False, message="...")
    result = evaluate_spec(spec, trace, "A", semantic_provider=judge(True))
    success = result.metrics["success"]  # purely mechanical rule: r = M
    assert success.channels == ["mechanical"]
    assert (success.semantic_detected, success.mechanical_detected, success.detected) == (None, False, False)


def test_combine_channels_table():
    both = {"semantic": True, "mechanical": True}
    assert combine_channels(False, True, both) is True
    assert combine_channels(True, False, both) is True
    assert combine_channels(None, False, both) is None
    assert combine_channels(False, None, both) is False
    assert combine_channels(None, True, both) is True
    assert combine_channels(None, False, {"semantic": False, "mechanical": True}) is False
    assert combine_channels(True, None, {"semantic": True, "mechanical": False}) is True
