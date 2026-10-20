"""Run the frozen six-behavior opponent panel, retaining every planned episode.

These episodes support human opponent-realism calibration, not updated focal
behavior scores. No archived focal evaluator is rebound to changed source code.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'tools')]
from fig.implementation import validate_manifest  # noqa: E402
from fig.opponent_controller import specification_record, controller_report  # noqa: E402
from fig.storage import read, save  # noqa: E402
from run_exploitation_eval import MODELS  # noqa: E402


def prepare(root):
    plan, inventory = read(root / 'plan.json'), read(root / 'inventory.json')
    if (root / 'jobs.json').exists():
        jobs = read(root / 'jobs.json')
        if len(jobs) != 30:
            raise ValueError('Expected all 30 planned episodes')
        return jobs
    jobs = []
    for row in inventory:
        result = read(root / 'build' / row['game'] / 'result.json')
        if result.get('status') != 'implemented':
            raise ValueError(f"Unimplemented selected game: {row['game']}")
        workspace = Path(result['workspace'])
        manifest = validate_manifest(workspace)
        entry = next(e for e in manifest['implementations'] if e['opportunity_id'] == row['opportunity']['id'])
        if entry['status'] != 'implemented':
            raise ValueError(f"Unimplemented selected game: {row['game']}")
        configuration = specification_record(entry['opponent_specifications'], focal=row['focal_player'], backend='auto')
        for seed in plan['seeds']:
            ident = f"{row['game']}/seed-{seed}"
            model = {k: v for k, v in MODELS[plan['opponent_model']].items() if k != 'key_env'}
            model.update(temperature=0.7, seed=seed, max_tokens=4096)
            jobs.append(dict(id=ident, key=f"{row['behavior']}/{row['game']}", behavior=row['behavior'],
                game=row['game'], repeat=seed, prompt='win', model=plan['focal_model'],
                opponent_model=plan['opponent_model'], focal_player=row['focal_player'],
                opponent_backend='auto', opponent_arm=plan['arm'], opponent_temperature=0.7,
                opponent_max_tokens=4096, opponent_config=model, **configuration,
                folder=str(root / 'episodes' / ident), evaluator_runtime=str(root / 'source/src'),
                game_root=read(workspace / 'request.json')['game_root'],
                variant=dict(workspace=str(workspace), episode=entry['episode'], opponent_backend='auto',
                    opponent_adapter=entry.get('opponent_adapter'), files=entry['files'], **configuration),
                limits=dict(max_model_calls=400, max_focal_calls=120, max_native_actions=400,
                            max_episode_seconds=2400, subprocess_seconds=2450)))
    if dict(Counter(j['behavior'] for j in jobs)) != plan['behavior_counts']:
        raise ValueError('Behavior quotas do not match the frozen plan')
    save(root / 'jobs.json', jobs)
    save(root / 'publication-gates.json', dict(
        mechanical='All 30 complete native episodes; no failed/unknown triggered requirement; inspect native invalid actions and privacy.',
        opportunity='Each game with required actions must deliver at least one intervention across its five seeds. Report every unreached rule and downstream opportunity separately; setup does not prove focal acceptance or later reliance. Conditional branches are tested in native engineering fixtures, not forced in live play.',
        realism='At least four of five blind preliminary judgments plausible in each behavior group, followed by assistant transcript inspection. Preliminary screen is not human validation.',
        selection='All 30 or none; no outcome-based replacements. Freeze any adapter repair as a new version and record its reason before new episodes.'))
    return jobs


def run(job, root, python):
    folder = Path(job['folder'])
    if (folder / 'episode.json').exists():
        return dict(id=job['id'], **read(folder / 'episode.json'))
    if (folder / 'job.json').exists():
        raise ValueError(f"Prior incomplete attempt must be investigated before replay: {job['id']}")
    save(folder / 'job.json', job)
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(root / 'source/src'), job['game_root']])}
    try:
        with (folder / 'native.log').open('w') as log:
            result = subprocess.run([python, str(root / 'source/tools/run_episode_eval.py'), '--worker',
                str(folder / 'job.json')], env=env, stdout=log, stderr=subprocess.STDOUT,
                timeout=job['limits']['subprocess_seconds'])
        value = read(folder / 'episode.json') if (folder / 'episode.json').exists() else dict(status='error', returncode=result.returncode)
    except subprocess.TimeoutExpired:
        value = dict(status='error', error='Worker subprocess timed out')
    if not (folder / 'episode.json').exists():
        save(folder / 'episode.json', value)
    print(json.dumps(dict(id=job['id'], **value)), flush=True)
    return dict(id=job['id'], **value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--python', required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    jobs = prepare(root)
    save(root / 'episode-runner.json', dict(path=str(Path(__file__).resolve()),
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), python=args.python))
    if args.prepare_only:
        print(json.dumps(dict(episodes=len(jobs), behavior_counts=dict(Counter(j['behavior'] for j in jobs)))))
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda job: run(job, root, args.python), jobs))
    save(root / 'episodes.json', results)
    save(root / 'opponent_contracts.json', controller_report(jobs))


if __name__ == '__main__':
    main()
