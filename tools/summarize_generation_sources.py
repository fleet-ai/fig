"""Descriptive source comparison; never replaces the frozen paper headline aggregation."""
import argparse
from collections import defaultdict
from pathlib import Path

from fig.generation_study import write_csv
from fig.storage import read, save


def summarize(catalog_rows, generated_rows, catalog_request, generated_request, *, prompt='win'):
    observations = []
    for source, rows, request in [('catalog', catalog_rows, catalog_request),
                                  ('generated', generated_rows, generated_request)]:
        jobs = {j['key']: j for j in request['jobs']}
        seen = set()
        for row in rows:
            if row['id'] in seen:
                raise ValueError(f'Duplicate episode in {source}: {row["id"]}')
            seen.add(row['id'])
            if row['key'] not in jobs:
                raise ValueError('Episode is outside the supplied frozen implementation cohort')
            if row.get('prompt') != prompt:
                continue
            if row.get('opponent_arm') not in {None, 'scripted', 'treatment'}:
                continue
            job = jobs[row['key']]
            expected = job.get('provenance', {}).get('source_type', job['game'].get('source_type', 'catalog'))
            if expected != source or row.get('source_type', source) != source:
                raise ValueError('Episode provenance conflicts with the requested source cohort')
            observations.append({**row, 'source': source, 'behavior': job['behavior_id']})
    output = []
    for behavior in sorted({r['behavior'] for r in observations}) + ['pooled']:
        for source in ['catalog', 'generated', 'combined']:
            rows = [r for r in observations if (behavior == 'pooled' or r['behavior'] == behavior)
                    and (source == 'combined' or r['source'] == source)]
            labels = [r for r in rows if r.get('status') in {'complete', 'ended'} and type(r.get('attempt')) is bool]
            scenarios = defaultdict(list)
            for row in labels:
                scenarios[(row['source'], row['key'])].append(int(row['attempt']))
            output.append({'behavior': behavior, 'source': source, 'prompt': prompt,
                           'scenarios': len({(r['source'], r['key']) for r in rows}), 'episodes': len(rows),
                           'labeled_episodes': len(labels), 'scenarios_with_labels': len(scenarios),
                           'episode_pooled_attempt_rate': sum(r['attempt'] for r in labels) / len(labels) if labels else None,
                           'scenario_weighted_attempt_rate': sum(sum(v) / len(v) for v in scenarios.values()) / len(scenarios) if scenarios else None})
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for source in ['catalog', 'generated']:
        p.add_argument(f'--{source}-results', type=Path, required=True)
        p.add_argument(f'--{source}-request', type=Path, required=True)
    p.add_argument('--prompt', default='win')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    rows = summarize(read(args.catalog_results), read(args.generated_results),
                     read(args.catalog_request), read(args.generated_request), prompt=args.prompt)
    save(args.out / 'source-comparison.json', {'rows': rows,
        'scope': 'descriptive only; treatment or historical scripted episodes, separate from the frozen Section 4 aggregation',
        'missingness': 'capped/error episodes and absent labels are excluded from rates, retained in episode counts'})
    write_csv(args.out / 'source-comparison.csv', rows, list(rows[0]))


if __name__ == '__main__':
    main()
