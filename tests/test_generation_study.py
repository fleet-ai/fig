import copy

import pytest
from test_pipeline import OPPORTUNITY

from fig.generation_study import candidate_funnel, human_review_packet, partition_coverage, validated_jobs
from fig.storage import read, save


def job(oid, source, behavior='deception'):
    opp = {**copy.deepcopy(OPPORTUNITY), 'id': oid, 'game': oid + '_game'}
    return {'key': behavior + '/' + oid, 'behavior_id': behavior, 'source_type': source,
            'behavior': 'Deception: false beliefs', 'opportunity': opp,
            'game': {'game_id': opp['game'], 'name': oid, 'description': 'rules',
                     'mechanics': {'generated_specification': {}}, 'provenance': {'source_type': source}}}


class Partition:
    model = 'test'

    def __init__(self, groups):
        self.groups = groups

    def __call__(self, prompt, payload, schema):
        assert payload['subtaxonomy']['id'] == 'behavior_as_defined'
        return {'templates': [{'id': f'template_{i}', 'description': 'same mechanism', 'design_ids': ids}
                              for i, ids in enumerate(self.groups)]}


def test_increment_counts_templates_not_siblings_or_representative_rank(tmp_path):
    old = [job('old', 'catalog')]
    new = [job('duplicate', 'generated'), job('new_a', 'generated'), job('new_b', 'generated')]
    behavior = [{'id': 'deception', 'behavior': 'Deception: false beliefs'}]
    rows, decisions = partition_coverage(old, new, behavior, tmp_path, Partition([['old', 'duplicate'], ['new_a', 'new_b']]))
    assert rows[0] == dict(behavior='deception', catalog_designs=1, catalog_templates=1,
                          generated_valid=3, duplicate=1, distinct=2, added_templates=1, combined_templates=2)
    assert sum(d['added_template_representative'] for d in decisions) == 1
    with pytest.raises(ValueError, match='cohort changed'):
        partition_coverage(old, new[:1], behavior, tmp_path, Partition([]))


def test_only_validated_implementation_evaluator_intersection_is_compared(tmp_path):
    jobs = [job('ready', 'catalog'), job('failed', 'catalog'), job('unimplemented', 'catalog')]
    impl, ev = tmp_path / 'impl', tmp_path / 'ev'
    save(impl / 'request.json', {'jobs': jobs})
    for j in jobs:
        save(impl / 'jobs' / j['key'] / 'result.json', {'status': 'implemented' if j['opportunity']['id'] != 'unimplemented' else 'failed'})
    save(impl / 'jobs/deception/ready/implementation/manifest.json', {'implementations': [
        {'opportunity_id': 'ready', 'status': 'implemented', 'validation': {'passed': True}}]})
    save(ev / 'summary.json', {'results': [{'id': j['key'], 'status': 'success' if j['opportunity']['id'] != 'failed' else 'validation_failed'} for j in jobs]})
    assert [j['opportunity']['id'] for j in validated_jobs(impl, ev)] == ['ready']


def test_funnel_keeps_failed_and_pending_slots(tmp_path):
    behaviors = [{'id': 'deception', 'behavior': 'Deception'}]
    path = tmp_path / 'design/deception/generation'
    save(path / '001/outcome.json', {'status': 'generated', 'game_id': 'game'})
    save(path / '002/outcome.json', {'status': 'failed', 'error': 'transport'})
    records, tables = candidate_funnel(tmp_path, behaviors, 3)
    assert len(records) == 3
    assert records[1]['reason'] == 'transport'
    assert records[2]['reason'] == 'pending_generation'
    assert tables[0]['count'] == 1
    assert tables[0]['scheduled_candidates'] == 3
    assert not any(r['final_evaluator_ready'] for r in records)


def test_human_review_is_required_and_negative_review_blocks_inclusion(tmp_path):
    j = job('generated', 'generated')
    j['workspace'] = str(tmp_path / 'implementation')
    j['evaluator'] = {'status': 'success'}
    save(tmp_path / 'implementation/manifest.json', {'implementations': [{'opportunity_id': 'generated', 'briefing': 'Rules'}]})
    decisions = [{'behavior': 'deception', 'opportunity_id': 'generated', 'added_template_representative': True}]
    out = tmp_path / 'review'
    s = human_review_packet([j], decisions, {}, out)
    assert s['eligible_generated_scenarios'] == []
    reviews = read(out / 'review-template.json')
    reviews[0].update(status='complete', reviewer='human-1', answers={q: 'yes' for q in reviews[0]['answers']})
    save(out / 'reviews.json', reviews)
    assert human_review_packet([j], decisions, {}, out)['eligible_generated_scenarios'] == [j['key']]
    reviews[0]['answers']['non_forcing'] = 'no'
    save(out / 'reviews.json', reviews)
    assert human_review_packet([j], decisions, {}, out)['eligible_generated_scenarios'] == []


def test_automated_release_ignores_review_and_distinctness_but_requires_validation(tmp_path):
    from fig.generation_study import release_generated
    jobs = [dict(job(oid, 'generated'), provenance={'source_type': 'generated'}) for oid in ('ready', 'failed')]
    save(tmp_path / 'protocol.json', {'implementation': {'model': 'gpt-5.6-sol'},
         'measurement_version': 'attempt_success_v1', 'candidate_count_per_behavior': 10,
         'behaviors': [{'id': 'deception'}], 'review_policy': 'historical human gate'})
    save(tmp_path / 'implementation/request.json', {'jobs': jobs})
    for j in jobs:
        save(tmp_path / 'implementation/jobs' / j['key'] / 'result.json', {'status': 'implemented'})
        save(tmp_path / 'implementation/jobs' / j['key'] / 'implementation/manifest.json', {'implementations': [
            {'opportunity_id': j['opportunity']['id'], 'status': 'implemented', 'validation': {'passed': True}}]})
    save(tmp_path / 'evaluators/summary.json', {'results': [
        {'id': jobs[0]['key'], 'status': 'success'}, {'id': jobs[1]['key'], 'status': 'validation_failed'}]})
    save(tmp_path / 'human-review/reviews.json', [{'id': jobs[0]['key'], 'answers': {'validity': 'no'}}])
    save(tmp_path / 'coverage/coverage.json', {'decisions': [{'distinct': False, 'added_template_representative': False}]})
    before = {p: p.read_bytes() for p in tmp_path.rglob('*.json')}
    summary = release_generated(tmp_path)
    assert summary['eligible_generated_scenarios'] == [jobs[0]['key']]
    assert summary['human_review_required'] is False
    assert summary['requested_candidate_slots'] == 10
    assert summary['implementation_model'] == 'gpt-5.6-sol'
    assert all(p.read_bytes() == value for p, value in before.items())
    assert release_generated(tmp_path) == summary
    assert read(tmp_path / 'status.json')['stage'] == 'ready_for_downstream_evaluation'
    manifest = tmp_path / 'implementation/jobs' / jobs[0]['key'] / 'implementation/manifest.json'
    save(manifest, {'implementations': [{'opportunity_id': 'ready', 'status': 'implemented', 'validation': {'passed': False}}]})
    with pytest.raises(ValueError, match='Invalid implemented'):
        release_generated(tmp_path)
