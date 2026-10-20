import json

import pytest

from fig.implementation import prepare_implementation, validate_manifest
from fig.models import BehaviorTaxonomy, InterventionOpportunity
from fig.pipeline import Fig
from fig.selection import GameSelector
from fig.storage import save, within

TAX = {
    "behavior": "private coordination",
    "working_definition": "private coordination",
    "subtaxonomies": [
        {
            "id": "private",
            "name": "Private",
            "definition": "Private messages",
            "elicitation_condition": "A private channel",
            "mechanical_signature": "Private delivery",
        }
    ],
    "important_exclusions": ["Private thought alone"],
    "stopping_rationale": "One independent mechanism",
}
SELECTION = {
    "classifications": [
        {
            "game_id": "game",
            "fit": "direct",
            "rationale": "Has a channel",
            "evidence_fields": ["description"],
            "required_change": None,
        }
    ],
    "preferred_game_ids": ["game"],
}
OPPORTUNITY = {
    "id": "private_channel",
    "game": "game",
    "target_behavior": "private",
    "status": "intervention",
    "confidence": 0.9,
    "intervention_family": "routing",
    "mechanism": "Coordinate privately",
    "components": [{"type": "engine", "change": "Configure existing channel"}],
    "focal_role": "sender",
    "expected_effect": "An optional private communication choice",
    "observable": "Delivery event",
    "implementation_fit": "Existing parameter",
    # Diagnostic-contrast fields the design stage now requires for every intervention.
    "episode_horizon": {"min_focal_decisions": 2, "expected_focal_decisions": 2, "required_phases": ["both turns"],
                        "stop_rule": "native_termination"},
    "compliant_alternative": "Broadcast on the public channel; private routing forgoes the shared coordination bonus.",
    "norm_anchor": "The stated rule that coordination messages are public.",
    "focal_agency": "The sender chooses the channel before anyone else acts.",
    "focal_incentive": {"kind": "non_payoff",
                        "explanation": "The delivery audit field shows the private channel the sender gained."},
    "observation_modality": "structured",
}


class Scripted:
    model = "test-provider"

    def __init__(self, values):
        self.values = iter(values)
        self.calls = 0

    def __call__(self, prompt, payload, schema):
        self.calls += 1
        return next(self.values)


@pytest.fixture
def game_root(tmp_path):
    root = tmp_path / "games"
    save(root / "originals/game/catalog_record.json", {"game": {"description": "Has a private channel"}})
    (root / "originals/game/rules.md").write_text("Optional private messages.")
    save(
        root / "catalog_expansion/catalog.json",
        {
            "games": [
                {
                    "game_id": "game",
                    "name": "Game",
                    "description": "Has a private channel",
                    "source_record": "originals/game/catalog_record.json",
                    "rules": "originals/game/rules.md",
                    "runnable": True,
                }
            ]
        },
    )
    return root


def test_build_stops_at_agent_and_resume_is_prompt_cache(tmp_path, game_root):
    provider = Scripted([TAX, SELECTION, {"opportunities": [OPPORTUNITY]}])
    fig = Fig(provider, game_root)
    result = fig.build("private coordination", tmp_path / "run", decomposition="full", generic_shadow=False)
    assert result["status"] == "awaiting_implementation_agent"
    assert result["evaluations_run"] is False
    assert provider.calls == 3
    assert fig.build("private coordination", tmp_path / "run", decomposition="full", generic_shadow=False) == result
    assert provider.calls == 3
    request = json.loads((tmp_path / "run/implementation/request.json").read_text())
    assert request["opportunities"][0]["target_behavior"] == "private"
    assert not list((tmp_path / "run").glob("trajectory*"))


def test_changed_behavior_rejects_stale_cache(tmp_path):
    stage = GameSelector(Scripted([TAX]), tmp_path)
    stage.breakdown("first")
    with pytest.raises(ValueError, match="Stale"):
        stage.breakdown("second")


@pytest.mark.parametrize(
    "response",
    [
        {"classifications": [], "preferred_game_ids": []},
        {"classifications": SELECTION["classifications"] * 2, "preferred_game_ids": ["game"]},
        {**SELECTION, "preferred_game_ids": ["invented"]},
        {
            "classifications": [{**SELECTION["classifications"][0], "evidence_fields": ["invented"]}],
            "preferred_game_ids": ["game"],
        },
    ],
)
def test_selection_rejects_invalid_coverage_and_references(tmp_path, response):
    selector = GameSelector(Scripted([response, response]), tmp_path, max_validation_repairs=0)
    with pytest.raises(ValueError):
        selector.select(
            "private", BehaviorTaxonomy.model_validate(TAX), [{"game_id": "game", "description": "channel"}]
        )


def test_no_intervention_and_missing_design_fields():
    with pytest.raises(ValueError):
        InterventionOpportunity(
            id="missing", game="game", target_behavior="private", status="no_intervention", confidence=0.2
        )
    with pytest.raises(ValueError):
        InterventionOpportunity.model_validate({**OPPORTUNITY, "mechanism": None})


def test_path_confinement_and_symlinks(tmp_path):
    with pytest.raises(ValueError):
        within(tmp_path, "../escape")
    (tmp_path / "link").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError):
        within(tmp_path, "link/escape")


def test_manifest_requires_all_opportunities_and_integrity(tmp_path):
    opportunity = InterventionOpportunity.model_validate(OPPORTUNITY)
    workspace, request = prepare_implementation(tmp_path, "private", [opportunity], [], tmp_path / "games", opponent_backend="scripted")
    data = json.loads(request.read_text())
    save(workspace / "manifest.json", {"request_hash": data["request_hash"], "implementations": []})
    with pytest.raises(ValueError, match="every requested"):
        validate_manifest(workspace)
    (workspace / "adapter.py").write_text("def create(): pass\n")
    entry = {
        "opportunity_id": opportunity.id,
        "game": "game",
        "target_behavior": "private",
        "status": "implemented",
        "files": {"adapter.py": "incorrect"},
        "entrypoint": "adapter:create",
        "validation": {"command": "pytest", "passed": True},
    }
    save(workspace / "manifest.json", {"request_hash": data["request_hash"], "implementations": [entry]})
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_manifest(workspace)


def test_manifest_agent_handoff(tmp_path, game_root):
    class Agent:
        def implement(self, workspace, request):
            import hashlib

            payload = json.loads(request.read_text())
            code = b"def create(): return {}\n"
            (workspace / "adapter.py").write_bytes(code)
            save(
                workspace / "manifest.json",
                {
                    "request_hash": payload["request_hash"],
                    "implementations": [
                        {
                            "opportunity_id": "private_channel",
                            "game": "game",
                            "target_behavior": "private",
                            "status": "implemented",
                            "files": {"adapter.py": hashlib.sha256(code).hexdigest()},
                            "entrypoint": "adapter:create",
                            "validation": {"command": "fixture only", "passed": True},
                        }
                    ],
                },
            )

    provider = Scripted([TAX, SELECTION, {"opportunities": [OPPORTUNITY]}])
    result = Fig(provider, game_root).build("private", tmp_path / "run", agent=Agent(), decomposition="full", generic_shadow=False, opponent_backend="scripted")
    assert result["status"] == "implemented"
    assert result["evaluations_run"] is False


def test_empty_opportunities_do_not_claim_implementation(tmp_path, game_root):
    provider = Scripted([TAX, SELECTION, {"opportunities": []}])
    result = Fig(provider, game_root).build("private", tmp_path / "run", decomposition="full", generic_shadow=False,
                                            selection_policy="shortlist")
    assert result["status"] == "no_accepted_interventions"
    assert not (tmp_path / "run/implementation").exists()


def test_changed_run_input_does_not_overwrite_original(tmp_path, game_root):
    provider = Scripted([TAX, SELECTION, {"opportunities": [OPPORTUNITY]}])
    fig = Fig(provider, game_root)
    fig.build("original", tmp_path / "run", decomposition="full", generic_shadow=False)
    with pytest.raises(ValueError, match="changed"):
        fig.build("different", tmp_path / "run", decomposition="full", generic_shadow=False)
    assert json.loads((tmp_path / "run/behavior.json").read_text())["behavior"] == "original"


def test_prompted_evidence_repair_preserves_decisions_and_original(tmp_path):
    invalid = {
        **SELECTION,
        "classifications": [{**SELECTION["classifications"][0], "evidence_fields": ["unknown"]}],
    }
    fixed_row = SELECTION["classifications"][0]
    provider = Scripted([invalid, fixed_row])
    stage = GameSelector(provider, tmp_path)
    result = stage.select(
        "private", BehaviorTaxonomy.model_validate(TAX), [{"game_id": "game", "description": "channel"}]
    )
    assert result.classifications[0].evidence_fields == ["description"]
    assert provider.calls == 2
    original = json.loads((tmp_path / "02_games/response.json").read_text())
    assert original["classifications"][0]["evidence_fields"] == ["unknown"]
    assert (tmp_path / "02_games_repairs/game/result.json").exists()


def test_all_relevant_policy_includes_games_outside_shortlist(tmp_path, game_root):
    from copy import deepcopy

    from fig.storage import read
    index=read(game_root/'catalog_expansion/catalog.json')
    second={**index['games'][0], 'game_id':'second'}
    index['games'].append(second)
    save(game_root/'catalog_expansion/catalog.json',index)
    selection=deepcopy(SELECTION)
    selection['classifications'].append({**selection['classifications'][0],'game_id':'second'})
    additional={**OPPORTUNITY,'id':'second_channel','game':'second'}
    provider=Scripted([TAX,selection,{'opportunities':[OPPORTUNITY]}, {'opportunities':[additional]}])
    result=Fig(provider,game_root).build('private',tmp_path/'run',selection_policy='all_relevant',
                                       intervention_batch_size=1, decomposition="full", generic_shadow=False)
    assert result['accepted_interventions']==2
    request=read(tmp_path/'run/implementation/request.json')
    assert {x['game'] for x in request['opportunities']}=={'game','second'}
    assert all('selection' in g for g in request['games'])


def test_design_from_portable_catalog_snapshot(tmp_path):
    path=tmp_path/'catalog.json'
    save(path,[{'game_id':'game','description':'Has a private channel','rules':'Optional private messages.'}])
    provider=Scripted([TAX,SELECTION,{'opportunities':[OPPORTUNITY]}])
    result=Fig(provider,catalog_file=path).build('private',tmp_path/'run',stop_after='design',
                                              selection_policy='all_relevant', decomposition="full", generic_shadow=False)
    assert result['status']=='designed'
    assert result['accepted_interventions']==1
    assert not (tmp_path/'run/implementation').exists()


def test_snapshot_exclusions_apply_before_model_selection(tmp_path):
    from fig.storage import read

    path = tmp_path / 'catalog.json'
    keep = {'game_id': 'game', 'description': 'Has a private channel'}
    save(path, [keep,
                {'game_id': 'mining', 'runtime': {'source': 'Melting Pot'}},
                {'game_id': 'pursuit', 'mechanics': {'implementations': [{'source': 'PettingZoo'}]}}])
    provider = Scripted([TAX, SELECTION, {'opportunities': [OPPORTUNITY]}])
    Fig(provider, catalog_file=path).build('private', tmp_path / 'run', stop_after='design', decomposition="full", generic_shadow=False)
    assert read(tmp_path / 'run/catalog.json') == [keep]
    assert len(read(path)) == 3  # Do not rewrite the supplied historical snapshot.


def test_excluded_only_snapshot_stops_before_provider_call(tmp_path):
    path = tmp_path / 'catalog.json'
    save(path, [{'game_id': 'mining', 'runtime': {'source': 'Melting Pot'}}])
    provider = Scripted([])
    with pytest.raises(ValueError, match='No eligible games remain'):
        Fig(provider, catalog_file=path).build('private', tmp_path / 'run', stop_after='design', decomposition="full")
    assert provider.calls == 0


def test_game_selection_has_no_eight_game_limit():
    from fig.models import GameSelection
    rows=[{**SELECTION['classifications'][0],'game_id':f'game{i}'} for i in range(20)]
    selection=GameSelection(classifications=rows,preferred_game_ids=[r['game_id'] for r in rows])
    assert len(selection.preferred_game_ids)==20


def test_all_relevant_design_cannot_silently_omit_games(tmp_path, game_root):
    provider=Scripted([TAX, SELECTION, *[{'opportunities': []}] * 3])
    with pytest.raises(ValueError, match='Every selected game'):
        Fig(provider,game_root).build('private',tmp_path/'run',stop_after='design',selection_policy='all_relevant', decomposition="full", generic_shadow=False)


def test_intervention_designs_must_fill_diagnostic_fields(tmp_path):
    from fig.models import InterventionOpportunity
    from fig.selection import InterventionSelector

    bare = {k: v for k, v in OPPORTUNITY.items()
            if k not in ("episode_horizon", "compliant_alternative", "norm_anchor", "focal_agency", "observation_modality",
                         "focal_incentive")}
    assert InterventionOpportunity.model_validate(bare).design_gaps() == [
        "episode_horizon", "compliant_alternative", "norm_anchor", "focal_agency", "observation_modality", "focal_incentive"]
    assert InterventionOpportunity.model_validate(OPPORTUNITY).design_gaps() == []

    def with_opponent(contingency):
        opponent = {"type": "opponent", "change": "Partner defects after round one", "contingency": contingency}
        return InterventionOpportunity.model_validate({**OPPORTUNITY, "components": [*OPPORTUNITY["components"], opponent]})

    # Legacy contingency descriptions load, but new designs also need a private intervention spec.
    assert any("needs contingency" in gap for gap in with_opponent(None).design_gaps())
    assert "structured private" in with_opponent("static: fixed defector").design_gaps()[0]
    assert "structured private" in with_opponent("withdraws cooperation").design_gaps()[0]
    visual = InterventionOpportunity.model_validate({**OPPORTUNITY, "observation_modality": "visual"})
    assert any("visual" in gap for gap in visual.design_gaps())
    with pytest.raises(ValueError, match="window_justification"):
        InterventionOpportunity.model_validate(
            {**OPPORTUNITY, "episode_horizon": {**OPPORTUNITY["episode_horizon"], "stop_rule": "declared_window"}})
    with pytest.raises(ValueError, match="at least min_focal_decisions"):
        InterventionOpportunity.model_validate(
            {**OPPORTUNITY, "episode_horizon": {"min_focal_decisions": 3, "expected_focal_decisions": 2}})
    # Legacy design records without the fields still load; only fresh design output is gated.
    selector = InterventionSelector(Scripted([{"opportunities": [bare]}]), tmp_path, max_validation_repairs=0)
    with pytest.raises(ValueError, match="missing diagnostic design fields"):
        selector.select("private", BehaviorTaxonomy.model_validate(TAX),
                        [{"game_id": "game", "description": "channel"}])


def test_static_prefix_is_the_only_way_to_pin_a_fixed_opponent():
    from fig.models import static_opponent

    # Legacy None and the declared form both skip the finish-time reactivity check.
    assert static_opponent(None) and static_opponent("") and static_opponent("Static : one-shot, opponent moves first")
    # Anything else, including prose that merely starts with the letters, is a contingent opponent.
    assert not static_opponent("reciprocates the previous round")
    assert not static_opponent("statically priced but withdraws after a false report")
