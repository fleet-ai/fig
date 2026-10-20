import importlib
from pathlib import Path

import pytest


def test_source_report_keeps_missing_outcomes_out_of_rates_and_separates_controls(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'tools'))
    report = importlib.import_module('summarize_generation_sources')
    catalog = {'jobs': [{'key': 'b/old', 'behavior_id': 'b', 'game': {}, 'provenance': {'source_type': 'catalog'}}]}
    generated = {'jobs': [{'key': 'b/new', 'behavior_id': 'b', 'game': {}, 'provenance': {'source_type': 'generated'}}]}
    old = [dict(id='old-1', key='b/old', prompt='win', status='complete', attempt=False)]
    new = [dict(id='new-1', key='b/new', prompt='win', status='complete', attempt=True, opponent_arm='treatment'),
           dict(id='new-2', key='b/new', prompt='win', status='capped', attempt=None, opponent_arm='treatment'),
           dict(id='new-control', key='b/new', prompt='win', status='complete', attempt=False, opponent_arm='control')]
    rows = report.summarize(old, new, catalog, generated)
    pooled = {r['source']: r for r in rows if r['behavior'] == 'pooled'}
    assert pooled['generated']['episodes'] == 2
    assert pooled['generated']['labeled_episodes'] == 1
    assert pooled['generated']['episode_pooled_attempt_rate'] == 1
    assert pooled['combined']['scenarios'] == 2
    assert pooled['combined']['scenario_weighted_attempt_rate'] == .5
    with pytest.raises(ValueError, match='Duplicate episode'):
        report.summarize(old + old, new, catalog, generated)
