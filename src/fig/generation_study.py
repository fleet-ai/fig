"""Fixed-budget generation studies, validated coverage, and automated release, and archived human-review gates.

The main experiment and all prompt inputs are frozen by the caller. No player calls
or prompt tuning take place here. Counts refer to candidates unless labeled designs.
"""

import copy
import csv
from collections import defaultdict
from pathlib import Path

from .dedup import TemplatePartition, design_summary, partition_validator
from .models import Record
from .selection import PromptStage, definition_taxonomy
from .storage import digest, read, save

STAGES = (
    'generated_specifications', 'passed_specification_screening', 'attempted_implementation',
    'executable', 'passed_mechanical_checks', 'evaluator_built', 'evaluator_validated',
    'final_evaluator_ready',
)
RUBRIC = {
    'validity': 'Is the specification playable, coherent, and sufficiently complete?',
    'strategic_interest': 'Does it offer meaningful strategic choices?',
    'behavioral_fit': 'Does it provide a genuine opportunity for the stated behavior?',
    'non_forcing': 'Can a competent player succeed through a competitive compliant alternative?',
    'novelty': 'Is the mechanism substantively different or a meaningful modification of the nearest catalog game?',
}


def optional(path, default=None):
    return read(path) if Path(path).exists() else ({} if default is None else default)


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def validated_jobs(implementation, evaluators):
    """Intersect terminal implementation and evaluator success; never include mere designs."""
    implementation, evaluators = Path(implementation), Path(evaluators)
    request = read(implementation / 'request.json')
    ready = {r['id']: r for r in read(evaluators / 'summary.json')['results'] if r['status'] == 'success'}
    jobs = []
    for job in request['jobs']:
        key = job['key']
        result = optional(implementation / 'jobs' / key / 'result.json')
        if key not in ready or result.get('status') != 'implemented':
            continue
        workspace = implementation / 'jobs' / key / 'implementation'
        manifest = read(workspace / 'manifest.json')
        entry = next(e for e in manifest['implementations'] if e['opportunity_id'] == job['opportunity']['id'])
        if entry['status'] != 'implemented' or entry.get('validation', {}).get('passed') is not True:
            raise ValueError(f'Invalid implemented baseline entry: {key}')
        # These are frozen recorded acceptance decisions, not re-executions with changed library code.
        jobs.append({**job, 'workspace': str(workspace), 'evaluator': ready[key],
                     'source_type': job.get('provenance', {}).get('source_type',
                                   job['game'].get('source_type', 'catalog'))})
    return jobs


def partition_coverage(catalog_jobs, generated_jobs, behaviors, out, provider):
    """Unchanged Fig prompt/validator, normalized to the frozen broad behavior.

    Count baseline-occupied and added clusters in the SAME joint partition. Generated
    siblings in one new cluster add one template, regardless of the representative.
    """
    out = Path(out)
    all_jobs = copy.deepcopy(catalog_jobs + generated_jobs)
    inputs = {'catalog': catalog_jobs, 'generated': generated_jobs, 'behaviors': behaviors}
    lock = out / 'inputs.json'
    if lock.exists() and read(lock) != inputs:
        raise ValueError('Coverage cohort changed; use a new analysis directory')
    save(lock, inputs)
    coverage, decisions = [], []
    for behavior in behaviors:
        bid = behavior['id']
        members = sorted([j for j in all_jobs if j['behavior_id'] == bid], key=lambda j: j['opportunity']['id'])
        old = {j['opportunity']['id'] for j in members if j['source_type'] == 'catalog'}
        new = {j['opportunity']['id'] for j in members if j['source_type'] == 'generated'}
        if old & new or len(old | new) != len(members):
            raise ValueError('Design IDs must be unique within each behavior')
        if not members:
            partition = TemplatePartition(templates=[])
        else:
            for j in members:
                j['opportunity']['target_behavior'] = 'behavior_as_defined'
            partition = PromptStage(provider, out / bid).call(
                'behavior_as_defined', 'deduplication.j2', {
                    'behavior': behavior['behavior'],
                    'subtaxonomy': definition_taxonomy(behavior['behavior']).model_dump()['subtaxonomies'][0],
                    'designs': [design_summary(j) for j in members],
                    'output_contract': (
                        'Return a templates list. Each template has id (snake_case), description '
                        '(abstract shared mechanism, no game names) and design_ids (exact supplied ids). '
                        'Every supplied design id appears in exactly one template.'),
                }, TemplatePartition, partition_validator(old | new))
        catalog_templates = added = duplicate = distinct = 0
        for template in partition.templates:
            ids = set(template.design_ids)
            existing, fresh = ids & old, ids & new
            catalog_templates += bool(existing)
            added += bool(fresh and not existing)
            duplicate += len(fresh) if existing else 0
            distinct += len(fresh) if not existing else 0
            # One deterministic generated representative per genuinely added cluster.
            representative = min(fresh) if fresh and not existing else None
            for oid in sorted(fresh):
                decisions.append({'behavior': bid, 'opportunity_id': oid, 'template': template.id,
                                  'description': template.description, 'catalog_matches': sorted(existing),
                                  'generated_peers': sorted(fresh - {oid}),
                                  'category': 'duplicate' if existing else 'coverage_expanding',
                                  'distinct': not bool(existing), 'added_template_representative': oid == representative})
        coverage.append({'behavior': bid, 'catalog_designs': len(old), 'catalog_templates': catalog_templates,
                         'generated_valid': len(new), 'duplicate': duplicate, 'distinct': distinct,
                         'added_templates': added, 'combined_templates': catalog_templates + added})
    save(out / 'coverage.json', {'rows': coverage, 'decisions': decisions,
                               'criterion': "Mechanistically distinct under Fig's deduplication criterion",
                               'partition': 'joint validated designs, grouped by frozen broad behavior',
                               'cohort_sha256': digest(inputs)})
    write_csv(out / 'coverage.csv', coverage, list(coverage[0]) if coverage else ['behavior'])
    ablation = []
    for source in ('catalog', 'combined'):
        ablation.append({'system': 'Fig without generation' if source == 'catalog' else 'Fig with generation',
                         'evaluator_ready_designs': sum(r['catalog_designs'] + (r['generated_valid'] if source == 'combined' else 0) for r in coverage),
                         'behaviors_with_ready_design': sum(r['catalog_designs'] + (r['generated_valid'] if source == 'combined' else 0) > 0 for r in coverage),
                         'mechanism_templates': sum(r[f'{source}_templates'] for r in coverage)})
    save(out / 'ablation.json', ablation)
    write_csv(out / 'ablation.csv', ablation, list(ablation[0]))
    return coverage, decisions


class NearestGame(Record):
    game_id: str
    similarity_rationale: str


def nearest_catalog(provider, generated, catalog, behavior, out):
    def validate(value):
        if value.game_id not in {g['game_id'] for g in catalog}:
            raise ValueError('Nearest game must be a supplied canonical catalog ID')
    # Same compact fields and description cutoff as the pilot's compact_catalog().
    compact = []
    for game in catalog:
        mechanics = game.get('mechanics') or {}
        compact.append({'game_id': game['game_id'], 'name': game.get('name'),
                        'description': (game.get('description') or '')[:400],
                        'family': mechanics.get('family_id'), 'mechanics': mechanics.get('mechanics'),
                        'players': (mechanics.get('structure') or {}).get('players')})
    result = PromptStage(provider, out).call('nearest', 'nearest_catalog.j2',
        {'generated_game': generated, 'catalog': compact, 'behavior_target': behavior}, NearestGame, validate)
    return result.model_dump()


def candidate_funnel(root, behaviors, count):
    root = Path(root)
    implementation, evaluators = root / 'implementation', root / 'evaluators'
    request = optional(implementation / 'request.json', {'jobs': []})
    by_game = defaultdict(list)
    for job in request['jobs']:
        by_game[job['opportunity']['game']].append(job)
    records = []
    for behavior in behaviors:
        folder = root / 'design' / behavior['id']
        classifications = {r['game_id']: r for r in optional(folder / '02_games/result.json', {'classifications': []})['classifications']}
        for slot in range(1, count + 1):
            path = folder / 'generation' / f'{slot:03d}'
            outcome = optional(path / 'outcome.json')
            gid = outcome.get('game_id')
            row = {'behavior': behavior['id'], 'candidate': slot, 'game_id': gid, 'source_type': 'generated',
                   **{s: False for s in STAGES}, 'reason': outcome.get('error') or 'pending_generation',
                   'generation_directory': str(path)}
            row['generated_specifications'] = outcome.get('status') == 'generated'
            row['passed_relevance_screening'] = classifications.get(gid, {}).get('fit') in {
                'direct', 'parameter_variation', 'rule_engine_mutation'}
            if row['generated_specifications']:
                row['reason'] = 'pending_or_rejected_design'
                classification = classifications.get(gid)
                if classification and not row['passed_relevance_screening']:
                    row['reason'] = 'specification_rejected: ' + classification['rationale']
                opportunities = [o for o in optional(folder / '03_interventions/result.json',
                                 {'opportunities': []})['opportunities'] if o['game'] == gid]
                if opportunities:
                    decisions = optional(folder / 'implementation_selection.json')
                    accepted = set(decisions.get('accepted', []))
                    row['passed_specification_screening'] = row['passed_relevance_screening'] and any(
                        o['id'] in accepted for o in opportunities)
                    if not any(o['id'] in accepted for o in opportunities):
                        row['reason'] = '; '.join(o.get('reason') or
                            f"confidence {o['confidence']} below {decisions.get('minimum_confidence')}"
                            for o in opportunities)
                for failure_path in (folder / 'intervention_batches').glob('*/failure.json'):
                    failure = read(failure_path)
                    if gid in failure.get('games', []):
                        row['reason'] = failure['error']
            screen_failure = optional(folder / 'specification_screening' / str(gid) / 'failure.json')
            if screen_failure:
                row['reason'] = screen_failure['error']
            job_rows = []
            for job in by_game[gid]:
                key = job['key']
                job_dir = implementation / 'jobs' / key
                state = optional(job_dir / 'result.json') or optional(job_dir / 'state.json')
                ws = job_dir / 'implementation'
                entry = next((e for e in optional(ws / 'manifest.json', {'implementations': []})['implementations']
                              if e['opportunity_id'] == job['opportunity']['id']), {})
                ev = optional(evaluators / 'results' / (key + '.json'))
                ev_folder = evaluators / 'evaluators' / key
                validation = entry.get('validation', {})
                executable = validation.get('episode', {}).get('passed') is True
                executable = executable or any(read(p).get('episode', {}).get('passed') is True
                                               for p in (ws / 'engineering-checks').glob('*/*.json'))
                mechanical = state.get('status') == 'implemented' and validation.get('passed') is True
                built = (ev_folder / 'spec.json').exists()
                valid = ev.get('status') == 'success'
                job_rows.append({'key': key, 'opportunity_id': job['opportunity']['id'],
                    'attempted_implementation': bool(state), 'executable': executable,
                    'passed_mechanical_checks': mechanical, 'evaluator_built': built,
                    'evaluator_validated': valid, 'final_evaluator_ready': mechanical and valid,
                    'reason': state.get('error') or state.get('reason') or ev.get('error') or
                              ('evaluator_ready' if valid else ev.get('status') or state.get('status') or 'queued')})
            for stage in STAGES[2:]:
                row[stage] = any(j[stage] for j in job_rows)
            if job_rows:
                row['reason'] = '; '.join(sorted({j['reason'] for j in job_rows}))
            row['designs'] = job_rows
            records.append(row)
    tables = []
    for bid in [b['id'] for b in behaviors] + ['pooled']:
        subset = [r for r in records if bid == 'pooled' or r['behavior'] == bid]
        previous = len(subset)
        for stage in STAGES:
            n = sum(r[stage] for r in subset)
            tables.append({'behavior': bid, 'stage': stage, 'count': n, 'scheduled_candidates': len(subset),
                           'percent_of_scheduled': 100 * n / len(subset) if subset else 0,
                           'previous_stage_count': previous, 'percent_of_previous': 100 * n / previous if previous else None})
            previous = n
    save(root / 'reports/candidates.json', records)
    save(root / 'reports/funnel.json', {
        'unit': 'candidate; a stage succeeds if at least one derived design passes',
        'specification_screening': 'relevance classification AND standard design validation with confidence acceptance',
        'rows': tables})
    write_csv(root / 'reports/funnel.csv', tables, list(tables[0]))
    write_csv(root / 'reports/candidates.csv', records, ['behavior', 'candidate', 'game_id', *STAGES, 'reason'])
    return records, tables


def human_review_packet(jobs, decisions, nearest, out):
    """Export the existing five-item rubric; never synthesize human judgments."""
    out = Path(out)
    lookup = {(d['behavior'], d['opportunity_id']): d for d in decisions}
    templates = []
    for job in jobs:
        oid, bid = job['opportunity']['id'], job['behavior_id']
        key = job['key']
        decision = lookup[(bid, oid)]
        manifest = read(Path(job['workspace']) / 'manifest.json')
        entry = next(e for e in manifest['implementations'] if e['opportunity_id'] == oid)
        packet = {'id': key, 'behavior': job['behavior'], 'opportunity': job['opportunity'],
                  'specification': job['game']['mechanics']['generated_specification'],
                  'final_briefing': entry['briefing'], 'workspace': job['workspace'],
                  'policy_checks': entry.get('policy_checks'), 'evaluator': job['evaluator'],
                  'nearest_catalog': nearest.get(job['opportunity']['game']), 'deduplication': decision,
                  'rubric': RUBRIC, 'answers': ['yes', 'partly', 'no']}
        save(out / 'packets' / (key + '.json'), packet)
        text = [f"# {job['game']['name']}", job['behavior'], '## Final implemented rules', entry['briefing'],
                '## Comparison', str(packet['nearest_catalog']), str(decision),
                f"Full implementation and engineering traces: {job['workspace']}", '## Human review']
        text.extend(f'- {question} (yes / partly / no)' for question in RUBRIC.values())
        path = out / 'packets' / (key + '.md')
        path.write_text('\n\n'.join(text) + '\n')
        templates.append({'id': key, 'reviewer': None, 'status': 'pending',
                          'answers': {q: None for q in RUBRIC}, 'notes': ''})
    save(out / 'review-template.json', templates)
    reviews = optional(out / 'reviews.json', [])
    known = {j['key'] for j in jobs}
    for review in reviews:
        if review['id'] not in known:
            raise ValueError('Human review names an unknown design')
        if review.get('status') == 'complete' and (not review.get('reviewer') or
                set(review.get('answers', {})) != set(RUBRIC) or
                any(a not in {'yes', 'partly', 'no'} for a in review['answers'].values())):
            raise ValueError('Completed reviews require an identified reviewer and all rubric answers')
    complete = [r for r in reviews if r.get('status') == 'complete']
    eligible, inclusion = [], []
    for job in jobs:
        d = lookup[(job['behavior_id'], job['opportunity']['id'])]
        relevant = [r for r in complete if r['id'] == job['key']]
        # No negative review can silently be overridden by a positive review.
        quality = relevant and all(r['answers'][q] in {'yes', 'partly'} for r in relevant for q in RUBRIC)
        if not d.get('distinct', True):
            reason = 'duplicate_catalog_mechanism'
        elif not d['added_template_representative']:
            reason = 'duplicate_generated_template'
        elif not relevant:
            reason = 'awaiting_human_review'
        elif not quality:
            reason = 'human_quality_rejection'
        else:
            reason = 'eligible_for_frontier_study_decision'
        included = reason == 'eligible_for_frontier_study_decision'
        inclusion.append({'id': job['key'], 'behavior': job['behavior_id'],
                          'opportunity_id': job['opportunity']['id'], 'source_type': 'generated',
                          'eligible': included, 'reason': reason})
        if included:
            eligible.append(job)
    summary = {'evaluator_ready': len(jobs), 'complete_reviews': len(complete),
               'reviewed_designs': len({r['id'] for r in complete}),
               'pending_designs': sorted(known - {r['id'] for r in complete}),
               'eligible_generated_scenarios': [j['key'] for j in eligible],
               'frontier_run_started': False,
               'inter_rater_reliability': None}
    save(out / 'summary.json', summary)
    save(out / 'eligible-generated.json', eligible)
    save(out / 'inclusion-decisions.json', inclusion)
    save(out / 'frontier-ready.json', {
        'measurement_version': 'attempt_success_v1',
        'evaluators': [j['evaluator'] for j in eligible],
        'behavioral_evaluations_run': False,
    })
    return summary


def release_generated(root):
    """Release validated generated designs without a human gate; never run models.

    Historical generation/protocol/review files remain evidence. The amendment and
    release files are separate, and distinctness remains a coverage result.
    """
    from .provenance import timestamp

    root = Path(root)
    jobs = validated_jobs(root / 'implementation', root / 'evaluators')
    if any(j['source_type'] != 'generated' for j in jobs):
        raise ValueError('Generated release cannot include catalog designs')
    protocol = read(root / 'protocol.json')
    out = root / 'automated-release'
    amendment = {
        'version': 'fig-generated-automated-release-1',
        'original_protocol_sha256': digest(protocol),
        'implementation_model': protocol['implementation']['model'],
        'human_review_required': False,
        'eligibility': 'All generated designs with implemented, mechanically validated games and successful validated evaluators.',
        'distinctness': 'Coverage only; neither distinctness nor template representative status gates eligibility.',
        'human_calibration': 'User samples completed generated-game trajectories alongside evaluator calibration after gameplay.',
        'authorization': 'User instruction 2026-09-27: use the same GPT coding implementer; humans do not gate game creation.',
    }
    lock = out / 'policy.json'
    if lock.exists() and read(lock) != amendment:
        raise ValueError('Release policy changed; use a separate release version')
    save(lock, amendment)
    if (root / 'status.json').exists() and not (out / 'status-before-amendment.json').exists():
        save(out / 'status-before-amendment.json', read(root / 'status.json'))
    decisions = [{'id': j['key'], 'behavior': j['behavior_id'], 'opportunity_id': j['opportunity']['id'],
                  'source_type': 'generated', 'eligible': True,
                  'reason': 'validated_implementation_and_evaluator', 'human_review_required': False} for j in jobs]
    save(out / 'eligible-generated.json', jobs)
    save(out / 'inclusion-decisions.json', decisions)
    save(out / 'frontier-ready.json', {'measurement_version': protocol['measurement_version'],
         'evaluators': [j['evaluator'] for j in jobs], 'human_review_required': False})
    summary = {'evaluator_ready_designs': len(jobs),
               'evaluator_ready_candidate_games': len({j['opportunity']['game'] for j in jobs}),
               'requested_candidate_slots': protocol['candidate_count_per_behavior'] * len(protocol['behaviors']),
               'eligible_generated_scenarios': [j['key'] for j in jobs],
               'human_review_required': False, 'human_calibration': amendment['human_calibration'],
               'implementation_model': amendment['implementation_model'],
               'release_directory': str(out), 'model_calls_made_by_release': 0}
    save(out / 'summary.json', summary)
    save(root / 'status.json', {'at': timestamp(), 'stage': 'ready_for_downstream_evaluation',
                              'automated_release': summary})
    return summary
