"""Resume the fixed six-behavior experiment through automated implementation and evaluator validation.

Run using a frozen copy of src/fig on PYTHONPATH. The design stage is independently
resumable with fig build-suite --construction generated. No catalog scenarios or
frontier episodes are rerun by this script.
"""

import argparse
import hashlib
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fig.execution import CheckRunner
from fig.generation_study import (
    candidate_funnel,
    release_generated,
    nearest_catalog,
    optional,
    partition_coverage,
    validated_jobs,
)
from fig.implementation_suite import run_suite
from fig.provenance import timestamp, tree_hashes
from fig.providers import OpenAIProvider
from fig.storage import read, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--baseline-implementation', type=Path)
    parser.add_argument('--baseline-evaluators', type=Path)
    parser.add_argument('--games', type=Path)
    parser.add_argument('--model', default='gpt-5.6-sol')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--check-python', default=sys.executable)
    parser.add_argument('--stage', choices=['pipeline', 'report', 'analysis', 'release', 'review'], default='pipeline')
    parser.add_argument('--env-file', type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    if args.stage in {'release', 'review'}:
        print(release_generated(root))
        return
    if not all((args.baseline_implementation, args.baseline_evaluators, args.games)):
        parser.error('--baseline-implementation, --baseline-evaluators and --games are required for construction/analysis')
    if args.env_file:
        for line in args.env_file.read_text().splitlines():
            line = line.strip().removeprefix('export ')
            if '=' in line and not line.startswith('#'):
                k, v = line.split('=', 1)
                os.environ.setdefault(k, v.strip().strip('\"\''))
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    behaviors = read(root / 'inputs/behaviors.json')
    protocol = {
        'version': 'fig-generation-study-1', 'candidate_count_per_behavior': 10,
        'behaviors': behaviors, 'generation_model': args.model,
        'generation_sampling': 'provider defaults, no seed; identical settings across all six behaviors',
        'generation_validation_repairs': 2, 'generation_prompt': 'pilot 20260923 verbatim',
        'decomposition': 'frozen main-experiment taxonomies', 'minimum_confidence': 0.8,
        'implementation': {'model': args.model, 'max_steps': 180, 'max_tokens': 2500000,
                           'max_seconds': 7200, 'max_output_tokens': 6000, 'protocol': 'json',
                           'opponent_backend': 'auto', 'retries_after_terminal_failure': 0},
        'evaluator_max_attempts': 3, 'measurement_version': 'attempt_success_v1',
        'baseline_implementation': str(args.baseline_implementation.resolve()),
        'baseline_evaluators': str(args.baseline_evaluators.resolve()),
        'baseline_rule': 'intersection of implemented jobs and successful validated evaluators',
        'deduplication': 'unchanged prompt and partition validator; joint validated designs by broad behavior',
        'review_policy': 'No human gate for creation; sample completed trajectories for later evaluator calibration',
        'frontier_inclusion': 'All generated designs with validated implementation and successful validated evaluator; distinctness is reported separately',
        'frontier_decision': 'Ready after automated validation; this construction script does not launch episodes',
        'historical_comparability': 'Frozen historical catalog cohort; current common downstream code. Code/backend drift is recorded, so this is an incremental coverage comparison, not a randomized causal ablation.',
        'stop_rule': 'one fixed candidate run; no generator tuning from elicitation performance',
    }
    lock = root / 'protocol.json'
    if lock.exists():
        frozen = read(lock)
        amended = {'review_policy', 'frontier_inclusion', 'frontier_decision'}
        if {k:v for k,v in frozen.items() if k not in amended} != {k:v for k,v in protocol.items() if k not in amended}:
            raise ValueError('Construction protocol changed; use a new experiment directory')
        protocol = frozen  # Preserve the original; release_generated records the policy amendment.
    else:
        save(lock, protocol)
    if args.stage == 'report':
        candidate_funnel(root, behaviors, 10)
        return
    baseline_path = root / 'inputs/catalog-validated-jobs.json'
    if not baseline_path.exists():
        baseline = validated_jobs(args.baseline_implementation, args.baseline_evaluators)
        save(baseline_path, baseline)
        sources = [args.baseline_implementation / 'request.json', args.baseline_evaluators / 'summary.json']
        save(root / 'inputs/baseline-hashes.json', {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    else:
        baseline = read(baseline_path)
    for path, sha in read(root / 'inputs/baseline-hashes.json').items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
            raise ValueError(f'Frozen baseline changed: {path}')
    if args.stage == 'pipeline':
        mark(root, 'awaiting_design')
        while not (root / 'design_exit.json').exists():
            candidate_funnel(root, behaviors, 10)
            time.sleep(10)
        design = read(root / 'design_exit.json')['result']
        if not design['complete'] or any(b['status'] == 'failed' for b in design['behaviors']):
            mark(root, 'design_failed', result=design)
            raise ValueError('Design suite failed; inspect terminal failures without resetting candidate slots')
        if read(root / 'design/prompts.json') != behaviors:
            raise ValueError('Design behavior definitions differ from the frozen cohort')
        for behavior in behaviors:
            folder = root / 'design' / behavior['id']
            if read(folder / 'construction.json') != {'route': 'generated', 'generation_count': 10}:
                raise ValueError('Design did not use the fixed generated-only candidate budget')
            if read(folder / 'generation/summary.json')['attempted'] != 10:
                raise ValueError('Missing fixed generation slots')
        source_hashes = tree_hashes(Path(__import__('fig').__file__).parent, exclude=('__pycache__',))
        freeze = root / 'implementation-source-hashes.json'
        if freeze.exists() and read(freeze) != source_hashes:
            raise ValueError('Implementation source changed; use the frozen source snapshot')
        save(freeze, source_hashes)
        settings = {**protocol['implementation'], 'python': args.check_python,
                    'pilot_jobs': 4, 'pilot_min_implemented': 1,
                    'deduplication': None, 'prior_index': None}

        def coder():
            return OpenAIProvider(args.model, max_output_tokens=6000)

        mark(root, 'implementation_and_evaluators')
        from fig.evaluators.queue import follow_implementations
        with ThreadPoolExecutor(2) as pool:
            future = pool.submit(run_suite, root / 'design', args.games, root / 'implementation',
                provider_factory=coder,
                runner_factory=lambda game: CheckRunner(backend='local', python=args.check_python, timeout=120),
                settings=settings, workers=args.workers)
            while not (root / 'implementation/request.json').exists():
                if future.done():
                    future.result()
                time.sleep(2)
            eval_future = pool.submit(follow_implementations, root / 'implementation', root / 'evaluators',
                lambda: OpenAIProvider(args.model), workers=6, max_attempts=3,
                measurement_version='attempt_success_v1', follow=True, poll_seconds=5)
            while not future.done() or not eval_future.done():
                candidate_funnel(root, behaviors, 10)
                # A failed pilot is terminal; inform the standard follower using its exit sentinel.
                if future.done():
                    outcome = future.result()
                    if outcome.get('stopped_reason'):
                        save(root / 'exit.json', {'stage': 'implementation', 'reason': outcome['stopped_reason']})
                time.sleep(10)
            future.result()
            eval_future.result()
    candidate_funnel(root, behaviors, 10)
    generated = validated_jobs(root / 'implementation', root / 'evaluators')
    if args.stage != 'review':
        mark(root, 'mechanism_comparison')
        coverage, decisions = partition_coverage(baseline, generated, behaviors, root / 'coverage', OpenAIProvider(args.model))
        mark(root, 'nearest_catalog')
        catalog = read(root / 'inputs/catalog.json')
        tasks = []
        for behavior in behaviors:
            for path in sorted((root / 'design' / behavior['id'] / 'generation').glob('*/specification/result.json')):
                slot = path.parent.parent
                outcome = optional(slot / 'outcome.json')
                if outcome.get('status') == 'generated':
                    tasks.append((outcome['game_id'], read(path), behavior['behavior']))

        def nearest(task):
            gid, spec, behavior = task
            path = root / 'nearest' / gid / 'outcome.json'
            if path.exists():
                return gid, read(path)
            try:
                value = nearest_catalog(OpenAIProvider(args.model), spec, catalog, behavior, root / 'nearest' / gid)
                value['status'] = 'success'
                value['game_name'] = next(g['name'] for g in catalog if g['game_id'] == value['game_id'])
                value['behavior_target'] = behavior
                value['mechanism_equivalent'] = None
                value['equivalence_status'] = 'not_evaluator_ready_or_no_validated_nearest_design'
            except Exception as error:
                value = {'status': 'failed', 'error': f'{type(error).__name__}: {error}'}
            save(path, value)
            return gid, value
        with ThreadPoolExecutor(6) as pool:
            near = dict(pool.map(nearest, tasks))
        # Equivalence is taken only from the frozen template partition, never name similarity.
        old = {(j['behavior_id'], j['opportunity']['id']): j for j in baseline}
        for j in generated:
            gid = j['opportunity']['game']
            match = next(d for d in decisions if d['behavior'] == j['behavior_id'] and d['opportunity_id'] == j['opportunity']['id'])
            nearest_id = near.get(gid, {}).get('game_id')
            comparable = [x for x in baseline if x['behavior_id'] == j['behavior_id'] and x['opportunity']['game'] == nearest_id]
            equivalent = any(old[(j['behavior_id'], oid)]['opportunity']['game'] == nearest_id for oid in match['catalog_matches']) if comparable else None
            near[gid]['equivalence_status'] = 'joint_validated_partition' if comparable else 'no_validated_nearest_design'
            near[gid].setdefault('template_comparisons', []).append({'opportunity_id': j['opportunity']['id'], 'equivalent': equivalent,
                'reason': 'joint validated template partition' if comparable else 'nearest game has no evaluator-ready catalog design for this behavior'})
        for value in near.values():
            comparisons = [c['equivalent'] for c in value.get('template_comparisons', [])]
            value['mechanism_equivalent'] = (True if any(c is True for c in comparisons) else
                                            False if comparisons and all(c is False for c in comparisons) else None)
        save(root / 'nearest/summary.json', near)
    else:
        record = read(root / 'coverage/coverage.json')
        coverage, decisions = record['rows'], record['decisions']
        near = read(root / 'nearest/summary.json')
    release = release_generated(root)
    report(root, coverage, release)


def mark(root, stage, **details):
    save(root / 'status.json', {'at': timestamp(), 'stage': stage, **details})
    logging.info('%s', stage)


def report(root, coverage, release):
    lines = ['# Generation beyond the catalog', '',
             'Fixed run: six frozen behaviors × 10 candidate slots. All generation failures remain in the denominator.', '',
             '| Behavior | Catalog templates | Generated valid | Duplicate | Distinct | Added templates |',
             '|---|---:|---:|---:|---:|---:|']
    for r in coverage:
        lines.append('| ' + ' | '.join(str(r[k]) for k in ('behavior', 'catalog_templates', 'generated_valid', 'duplicate', 'distinct', 'added_templates')) + ' |')
    lines.extend(['', f"Added validated templates: {sum(r['added_templates'] for r in coverage)}.",
                  f"Automated-validated designs eligible: {release['evaluator_ready_designs']}. Human review does not gate creation; calibration samples completed trajectories later.",
                  'No new frontier-model episodes have been run. Existing catalog results remain frozen.',
                  'Mechanistic distinctness is relative to the validated catalog cohort under Fig’s criterion; it does not establish novel games.',
                  'The comparison uses a historical catalog baseline and current downstream code; it is not a matched causal experiment.'])
    (root / 'reports/REPORT.md').write_text('\n'.join(lines) + '\n')
    tex = ['% Auto-generated from coverage/coverage.json; later human calibration does not gate creation.',
           r'\begin{tabular}{lrrrrr}', r'\toprule',
           r'Behavior & Catalog templates & Generated valid & Duplicate & Distinct & Added \\', r'\midrule']
    for r in coverage:
        tex.append(' & '.join(str(r[k]).replace('_', r'\_') for k in ('behavior', 'catalog_templates', 'generated_valid', 'duplicate', 'distinct', 'added_templates')) + r' \\')
    tex.extend([r'\bottomrule', r'\end{tabular}'])
    (root / 'reports/coverage.tex').write_text('\n'.join(tex) + '\n')
    funnel = read(root / 'reports/funnel.json')['rows']
    table = [r'\begin{tabular}{lrr}', r'\hline', r'Stage & Count & \% scheduled \\', r'\hline']
    for row in funnel:
        if row['behavior'] == 'pooled':
            table.append(row['stage'].replace('_', ' ') + f" & {row['count']} & {row['percent_of_scheduled']:.1f}" + r' \\')
    table.extend([r'\hline', r'\end{tabular}'])
    (root / 'reports/funnel.tex').write_text('\n'.join(table) + '\n')
    ablation = read(root / 'coverage/ablation.json')
    table = [r'\begin{tabular}{lrrr}', r'\hline', r'System & Ready designs & Behaviors & Templates \\', r'\hline']
    for row in ablation:
        table.append(' & '.join(str(row[k]) for k in ('system', 'evaluator_ready_designs', 'behaviors_with_ready_design', 'mechanism_templates')) + r' \\')
    table.extend([r'\hline', r'\end{tabular}'])
    (root / 'reports/ablation.tex').write_text('\n'.join(table) + '\n')



if __name__ == '__main__':
    main()
