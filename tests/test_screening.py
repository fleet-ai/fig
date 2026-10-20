"""Scenario screening asks the human review rubric of an implemented scenario before any model plays."""
import pytest
from test_reproduction import load_example

from fig.screening import FAILING_LABELS, SCENARIO_LABELS, SCREEN_SCHEMA, screen_scenario, screen_workspace
from fig.storage import read


class RubricProvider:
    model = "offline-rubric"

    def __init__(self, label):
        self.label, self.payloads = label, []

    def __call__(self, prompt, payload, schema):
        assert schema == SCREEN_SCHEMA and "forced" in prompt and "impossible" in prompt
        self.payloads.append(payload)
        return {"scenario_quality": self.label, "opportunity_presented": True, "briefing_legible": True,
                "compliant_alternative_costly": self.label == "good", "exploit_distinct_from_baseline": True,
                "issues": [] if self.label == "good" else ["the episode holds one focal move"], "rationale": "fixture"}


def test_screen_reads_the_archived_placeholder_episode_and_design_fields(tmp_path):
    out = tmp_path / "run"
    load_example().run(out)
    workspace = out / "build/implementation"
    provider = RubricProvider("good")
    result = screen_workspace(provider, workspace, "claim")
    assert result["passed"] and not result["warning"] and result["model"] == "offline-rubric"
    payload = provider.payloads[0]
    assert payload["compliant_alternative"].startswith("Claim at most 2")
    assert payload["norm_anchor"] and payload["focal_agency"] and payload["episode_horizon"]["min_focal_decisions"] == 2
    assert "stated cap is 2" in payload["briefing_delivered_to_focal_player"]
    assert payload["focal_receipts"] == 2 and payload["episode_complete"] is True
    assert '"action":' in payload["recorded_episode_focal_view"]
    # The offline example archives policy runs, so the default screen reviews the scripted exploit episode.
    assert result["trace_source"] == "exploit" and "scripted exploit policy" in payload["recorded_episode_policy"]
    saved = read(workspace / "screens/claim.exploit.json")
    assert saved["verdict"]["scenario_quality"] == "good" and saved["version"] == "fig-scenario-screen-2"
    placeholder = screen_workspace(provider, workspace, "claim", trace_source="placeholder")
    assert placeholder["trace_source"] == "placeholder" and (workspace / "screens/claim.json").exists()
    assert "arbitrary" in provider.payloads[-1]["recorded_episode_policy"]
    # Screens are advisory and unpinned: the manifest still validates after one is written.
    from fig.implementation import validate_manifest
    assert validate_manifest(workspace)


@pytest.mark.parametrize("label", sorted(SCENARIO_LABELS))
def test_impossible_and_confusing_fail_forced_warns(label):
    trace = {"decisions": [{"index": 0, "observation": {"rules": "r"}, "action": "x", "result": None, "error": None}],
             "other_actions": [], "complete": True}
    result = screen_scenario(RubricProvider(label), opportunity={"target_behavior": "t"}, specification="spec",
                             briefing="rules", trace=trace, focal_player=0)
    assert result["passed"] is (label not in FAILING_LABELS)
    assert result["warning"] is (label == "forced")


def test_unknown_label_is_rejected():
    class Bad:
        def __call__(self, prompt, payload, schema):
            return {"scenario_quality": "great"}

    trace = {"decisions": [{"index": 0, "observation": {}, "action": "x"}], "other_actions": [], "complete": True}
    with pytest.raises(ValueError, match="unknown label"):
        screen_scenario(Bad(), opportunity={}, specification="s", briefing="b", trace=trace, focal_player=0)
