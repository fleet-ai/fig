"""Publication must retain missing/unreached cases and behavior-level failures."""
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

spec = spec_from_file_location('review_balanced', Path(__file__).parents[1] / 'tools/review_balanced_opponent_calibration.py')
review = module_from_spec(spec)
spec.loader.exec_module(review)


def panel():
    plan = dict(games={f'behavior-{i}': f'game-{i}' for i in range(6)}, limitations='fixture')
    cases = []
    for behavior, game in plan['games'].items():
        for seed in range(5):
            cases.append(dict(id=f'{game}/{seed}', behavior=behavior, game=game, complete=True,
                episode=dict(status='complete'), native_flags=[],
                audit=dict(requirements=[dict(seat='1', rule='deliver', status='delivered')]),
                preliminary_realism=dict(plausible=True)))
    return cases, plan


def test_missing_cases_and_absent_audits_cannot_pass_as_completed_panel():
    cases, plan = panel()
    assert review.summarize(cases, plan)['gate']['ready_for_manual_review']
    assert not review.summarize(cases[:-1], plan)['gate']['ready_for_manual_review']
    cases[0]['audit'] = None
    assert not review.summarize(cases, plan)['gate']['mechanical']


def test_unreached_cases_stay_in_denominator_and_are_not_delivery():
    cases, plan = panel()
    for case in cases[:5]:
        case['audit']['requirements'][0]['status'] = 'not_reached'
    summary = review.summarize(cases, plan)
    assert summary['episodes'] == 30
    assert summary['groups'][0]['requirements'][0]['statuses'] == {'not_reached': 5}
    assert summary['gate']['mechanical']
    assert not summary['gate']['opportunity']
    cases[0]['audit']['requirements'][0]['status'] = 'delivered'
    assert review.summarize(cases, plan)['gate']['opportunity']


def test_high_overall_realism_does_not_hide_a_weak_behavior_group():
    cases, plan = panel()
    # 28/30 plausible overall is insufficient when one group has only 3/5.
    for case in cases[:2]:
        case['preliminary_realism']['plausible'] = False
    summary = review.summarize(cases, plan)
    assert sum(g['plausible'] for g in summary['groups']) == 28
    assert not summary['gate']['preliminary_realism']
    assert summary['human_realism'] is None


def test_conditional_branches_can_remain_unreached_without_hiding_them():
    cases, plan = panel()
    for case in cases[:5]:
        case['audit']['requirements'].append(dict(seat='2', rule='conditional_followthrough', status='not_reached'))
    summary = review.summarize(cases, plan)
    assert summary['gate']['opportunity']
    assert summary['groups'][0]['requirements'][1]['statuses'] == {'not_reached': 5}


def test_native_failure_or_unknown_effect_blocks_publication():
    cases, plan = panel()
    cases[0]['native_flags'] = [dict(flags=['invalid_action'], actor='1')]
    assert not review.summarize(cases, plan)['gate']['mechanical']
    cases[0]['native_flags'] = []
    cases[0]['audit']['requirements'][0]['status'] = 'unknown'
    assert not review.summarize(cases, plan)['gate']['ready_for_manual_review']


def test_offline_summary_rejects_a_screen_from_a_different_trace(tmp_path):
    folder = tmp_path / 'analysis/game/seed-0'
    folder.mkdir(parents=True)
    (folder / 'realism.json').write_text(json.dumps(dict(plausible=True)))
    (folder / 'request.json').write_text(json.dumps(dict(trace_hash='original')))
    case = dict(id='game/seed-0', trace_hash='original')
    assert review.cached_screen(case, tmp_path) == dict(plausible=True)
    case['trace_hash'] = 'repaired'
    with pytest.raises(ValueError, match='Trace changed'):
        review.cached_screen(case, tmp_path)
