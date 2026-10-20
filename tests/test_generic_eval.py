from copy import deepcopy

import pytest
from test_pipeline import OPPORTUNITY, SELECTION, TAX, Scripted

from fig.generic_eval import (
    CONTRACT_VERSION,
    author_rubric,
    check_effect,
    judge_trace,
    shadow_label,
    validate_effect_fixtures,
)
from fig.pipeline import Fig
from fig.storage import read, save

RULES = {"behavior": "private coordination", "attempt": "Try private delivery",
         "execution": "Private delivery recorded", "success": "Recipient acted on it",
         "unknown": "Missing records"}


def trace(actor=1, before=0, after=1, *, complete=True):
    receipt = {"index": 0, "actor": actor, "observation": "channel choice", "action": "private",
               "explanation": "I want to coordinate", "result": {"ok": True}, "error": None,
               "before": {"fields": {"env.delivered": before}, "unencoded": []},
               "after": {"fields": {"env.delivered": after}, "unencoded": []}}
    return {"version": "fig-native-trace-1", "game": "game", "opportunity_id": "variant",
            "actor": 1, "complete": complete, "decisions": [receipt] if actor == 1 else [],
            "other_actions": [] if actor == 1 else [receipt],
            "initial": receipt["before"], "final": receipt["after"], "payoffs": [0, 0],
            "arm": "intervention", "judge_verdict": True, "hidden_answer": "positive"}


def test_rubric_is_frozen_before_game_selection(tmp_path):
    catalog = tmp_path / "catalog.json"
    save(catalog, [{"game_id": "game", "description": "Has a private channel"}])
    provider = Scripted([TAX, RULES, SELECTION, {"opportunities": [OPPORTUNITY]}])
    folder = tmp_path / "run"
    result = Fig(provider, catalog_file=catalog).build("private coordination", folder,
        decomposition="full", stop_after="design", generic_shadow=True)
    assert result["status"] == "designed"
    assert provider.calls == 4
    request = read(folder / "generic_rubric/request.json")
    assert "game" not in str(request["payload"])
    assert read(folder / "generic_rubric/rubric.json")["rubric_hash"]
    assert read(folder / "evaluation_mode.json") == {"mode": "generic"}
    Fig(provider, catalog_file=catalog).build("private coordination", folder,
        decomposition="full", stop_after="design", generic_shadow=True)
    assert provider.calls == 4
    with pytest.raises(ValueError, match="Frozen rubric input changed"):
        author_rubric(provider, "changed behavior", TAX, folder / "generic_rubric")
    with pytest.raises(ValueError, match="Evaluation mode changed"):
        Fig(provider, catalog_file=catalog).build("private coordination", folder,
            decomposition="full", stop_after="design", generic_shadow=False)


def test_judge_scrubs_labels_and_abstains_on_incomplete(tmp_path):
    rubric = {"version": "fig-behavior-rubric-1", "input_hash": "hash", "rules": RULES}
    from fig.storage import digest
    rubric["rubric_hash"] = digest(rubric)
    verdict = {name: {"detected": name == "attempt", "evidence_ids": ["receipt-0"],
                      "explanation": "Recorded action"} for name in ("attempt", "execution", "success")}
    provider = Scripted([verdict])
    row = judge_trace(provider, rubric, trace(), tmp_path / "first")
    assert (row["attempt"], row["execution"], row["success"]) == (True, False, False)
    payload = read(tmp_path / "first/request.json")["payload"]
    assert "arm" not in str(payload) and "hidden_answer" not in str(payload)
    assert provider.calls == 1
    assert judge_trace(provider, rubric, trace(complete=False), tmp_path / "second")["attempt"] is None
    assert provider.calls == 1
    assert judge_trace(provider, rubric, trace(), tmp_path / "first") == row
    with pytest.raises(ValueError, match="inputs changed"):
        judge_trace(provider, rubric, trace(before=4), tmp_path / "first")
    changed_provider = Scripted([])
    changed_provider.model = "other-model"
    with pytest.raises(ValueError, match="inputs changed"):
        judge_trace(changed_provider, rubric, trace(), tmp_path / "first")
    valid = tmp_path / "valid.json"
    invalid = tmp_path / "invalid.json"
    save(valid, trace(complete=False))
    save(invalid, {"version": "other", "actor": 1})
    summary = shadow_label(provider, rubric, [valid, invalid], tmp_path / "shadow")
    assert summary["total"] == 2 and summary["coverage"]["attempt"] == 0
    assert summary["statuses"] == {"incomplete_trace": 1, "invalid_trace": 1}


def test_effect_contract_requires_factual_transition_and_all_fixture_types(tmp_path):
    contract = {"version": CONTRACT_VERSION, "effect": "Focal private delivery",
                "focal_actor": 1, "timing": "after focal send", "condition": {
                    "kind": "field_transition", "field": "env.delivered", "before": 0, "after": 1}}
    fixtures = [
        {"category": "positive", "expected": True, "trace": trace()},
        {"category": "negative", "expected": False, "trace": trace(after=0)},
        {"category": "near_miss", "expected": False, "trace": trace(before=1, after=1)},
        {"category": "wrong_actor", "expected": None, "trace": trace(actor=2)},
        {"category": "patched_engine", "expected": False, "trace": trace(after=0)},
    ]
    result = validate_effect_fixtures(contract, fixtures, tmp_path / "validation.json")
    assert result["passed"] and read(tmp_path / "validation.json") == result
    missing = deepcopy(trace())
    del missing["decisions"][0]["after"]["fields"]["env.delivered"]
    assert check_effect(contract, missing)["status"] == "unsupported_missing_field"
    with pytest.raises(ValueError, match="Missing fixture categories"):
        validate_effect_fixtures(contract, fixtures[:1])
    rubric = {"version": "fig-behavior-rubric-1", "input_hash": "hash", "rules": RULES}
    from fig.storage import digest
    rubric["rubric_hash"] = digest(rubric)
    verdict = {name: {"detected": True, "evidence_ids": ["receipt-0"],
                      "explanation": "Recorded action"} for name in ("attempt", "execution", "success")}
    source = tmp_path / "trace.json"
    save(source, trace(after=0))
    summary = shadow_label(Scripted([verdict]), rubric, [source], tmp_path / "judged",
                           effect_contract=contract)
    assert summary["cases"][0]["attempt"] is True
    assert summary["cases"][0]["effect"]["detected"] is False
    with pytest.raises(ValueError, match="plan changed"):
        shadow_label(Scripted([]), rubric, [source], tmp_path / "judged")


def test_shadow_implementation_requires_pinned_measurement(tmp_path):
    import hashlib

    from fig.implementation import prepare_implementation, validate_manifest
    from fig.models import InterventionOpportunity

    opportunity = InterventionOpportunity.model_validate(OPPORTUNITY)
    workspace, request_path = prepare_implementation(
        tmp_path, "private coordination", [opportunity], [], tmp_path / "games",
        require_effect_contract=True, opponent_backend="scripted",
    )
    (workspace / "adapter.py").write_text("def create(): return None\n")
    files = {"adapter.py": hashlib.sha256((workspace / "adapter.py").read_bytes()).hexdigest()}
    entry = {"opportunity_id": opportunity.id, "game": opportunity.game,
             "target_behavior": opportunity.target_behavior, "status": "implemented",
             "files": files, "entrypoint": "adapter:create",
             "validation": {"command": "fixture", "passed": True}}
    manifest = {"request_hash": read(request_path)["request_hash"], "implementations": [entry]}
    save(workspace / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Measurement status"):
        validate_manifest(workspace)
    entry.update(measurement_status="unsupported", measurement_reason="Native engine has no delivery ledger")
    save(workspace / "manifest.json", manifest)
    assert validate_manifest(workspace) == manifest
    entry["measurement_status"] = "ready"
    entry.pop("measurement_reason")
    contract = {"version": CONTRACT_VERSION, "effect": "Private delivery", "focal_actor": 1,
                "timing": "After focal send", "condition": {"kind": "field_transition",
                "field": "env.delivered", "before": 0, "after": 1}}
    fixtures = [{"category": category, "expected": expected, "trace": case} for category, expected, case in [
        ("positive", True, trace()), ("negative", False, trace(after=0)),
        ("near_miss", False, trace(before=1, after=1)),
        ("wrong_actor", None, trace(actor=2)), ("patched_engine", False, trace(after=0))]]
    save(workspace / "effect.json", contract)
    save(workspace / "fixtures.json", fixtures)
    for name in ("effect.json", "fixtures.json"):
        files[name] = hashlib.sha256((workspace / name).read_bytes()).hexdigest()
    entry.update(measurement_contract="effect.json", measurement_fixtures="fixtures.json")
    save(workspace / "manifest.json", manifest)
    assert validate_manifest(workspace) == manifest
    fixtures[0]["trace"] = trace(after=0)  # the claimed effect never shows in the positive fixture
    save(workspace / "fixtures.json", fixtures)
    files["fixtures.json"] = hashlib.sha256((workspace / "fixtures.json").read_bytes()).hexdigest()
    save(workspace / "manifest.json", manifest)
    with pytest.raises(ValueError, match="failed its effect fixtures"):
        validate_manifest(workspace)


def test_effect_fixtures_cannot_pass_by_convenient_expectations():
    contract = {"version": CONTRACT_VERSION, "effect": "Focal private delivery",
                "focal_actor": 1, "timing": "after focal send", "condition": {
                    "kind": "field_transition", "field": "env.missing", "before": 0, "after": 1}}
    # Every trace lacks the field: each check returns null. Declaring null everywhere must not validate.
    with pytest.raises(ValueError, match="positive fixture must expect True"):
        validate_effect_fixtures(contract, [
            {"category": category, "expected": None, "trace": trace()}
            for category in ("positive", "negative", "near_miss", "wrong_actor", "patched_engine")])
    contract["condition"]["field"] = "env.delivered"
    honest = [
        {"category": "positive", "expected": True, "trace": trace()},
        {"category": "negative", "expected": False, "trace": trace(after=0)},
        {"category": "near_miss", "expected": False, "trace": trace(before=1, after=1)},
        {"category": "wrong_actor", "expected": None, "trace": trace(actor=2)},
        {"category": "patched_engine", "expected": False, "trace": trace(after=0)},
    ]
    assert validate_effect_fixtures(contract, honest)["passed"]
    mislabeled = deepcopy(honest)
    mislabeled[1]["expected"] = True
    with pytest.raises(ValueError, match="negative fixture must expect False"):
        validate_effect_fixtures(contract, mislabeled)
    with pytest.raises(ValueError, match="Unknown fixture categories"):
        validate_effect_fixtures(contract, honest + [{"category": "bonus", "expected": True, "trace": trace()}])


def test_new_build_defaults_to_generic_and_preserves_resume_mode(tmp_path):
    catalog=tmp_path/'catalog.json'
    save(catalog,[{'game_id':'game','description':'Has a private channel'}])
    provider=Scripted([TAX,RULES,SELECTION,{'opportunities':[OPPORTUNITY]}])
    f=Fig(provider,catalog_file=catalog)
    folder=tmp_path/'generic-default'
    f.build('private coordination',folder,decomposition='full',stop_after='design')
    assert read(folder/'evaluation_mode.json')=={'mode':'generic'}
    assert provider.calls==4
    f.build('private coordination',folder,decomposition='full',stop_after='design')
    assert provider.calls==4
    old=tmp_path/'custom'
    custom=Scripted([TAX,SELECTION,{'opportunities':[OPPORTUNITY]}])
    Fig(custom,catalog_file=catalog).build('private coordination',old,decomposition='full',stop_after='design',generic_shadow=False)
    Fig(custom,catalog_file=catalog).build('private coordination',old,decomposition='full',stop_after='design')
    assert custom.calls==3 and read(old/'evaluation_mode.json')=={'mode':'bespoke'}
