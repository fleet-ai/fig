"""Manifest-driven selection, mutation construction and evaluator generation."""
import hashlib
import os
from pathlib import Path

from .agent import MutationAgent, file_hash
from .evaluators import EvaluatorBuilder, validate_bundle
from .execution import PROBE_OUTPUT_LIMIT, digest_output
from .implementation import validate_manifest
from .pipeline import Fig
from .provenance import provider_record, runtime_record, tree_hashes
from .storage import digest, read, save, within


def catalog_lock(root):
    """Pin the distributable catalog tree; keep environments/build output separate."""
    root = Path(root).resolve()
    pins = {}
    excluded = {'.git', '__pycache__', '.pytest_cache', '.ruff_cache', 'node_modules'}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in excluded and not d.startswith('.venv'))
        for name in [*dirs, *files]:
            path = Path(directory)/name
            if path.is_symlink():
                raise ValueError(f'Materialize symlink before publishing catalog: {path.relative_to(root)}')
        for name in sorted(files):
            if name == '.env' or name.startswith('.env.'):
                continue
            path = Path(directory)/name
            pins[str(path.relative_to(root))] = file_hash(path)
    if 'catalog_expansion/catalog.json' not in pins:
        raise ValueError('Expected a Gameable catalog tree')
    return {'version':'fig-catalog-lock-1', 'files':pins, 'tree_hash':digest(pins)}


def verify_catalog(root, lock):
    if lock.get('version')!='fig-catalog-lock-1' or not lock.get('files'):
        raise ValueError('Invalid catalog lock')
    if digest(lock['files'])!=lock['tree_hash']:
        raise ValueError('Catalog lock hash mismatch')
    if catalog_lock(root)['files'] != lock['files']:
        raise ValueError('Catalog tree differs from lock (added, removed or changed files)')
    for name, sha in lock['files'].items():
        if Path(name).is_absolute() or file_hash(within(root,name))!=sha:
            raise ValueError(f'Catalog source changed: {name}')


def reproduce(config_file, out_dir, *, provider_factory, runner):
    config_file, out = Path(config_file).resolve(), Path(out_dir).resolve()
    if runner.backend == 'docker' and not (runner.image.startswith('sha256:') or '@sha256:' in runner.image):
        raise ValueError('Reproduction requires an immutable Docker image digest, not a mutable tag')
    config = read(config_file)
    if config.get('version')!='fig-reproduction-1':
        raise ValueError('Expected fig-reproduction-1 configuration')
    root = (config_file.parent/config['games']).resolve()
    if out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError('Catalog and output must be separate trees')
    lock = read(config_file.parent/config['catalog_lock'])
    verify_catalog(root,lock)
    behavior = (config_file.parent/config['behavior_file']).read_text()
    design = provider_factory(config['models']['design'])
    coder = provider_factory(config['models']['mutation'])
    judge_builder = provider_factory(config['models']['evaluator'])
    budgets = config.get('budgets',{})
    # Injected fakes need not expose a per-reply cap; set it before provenance records the provider.
    if hasattr(coder,'max_output_tokens'):
        coder.max_output_tokens = budgets.get('mutation_output_tokens',6000)
    if hasattr(coder, 'native_tools'):
        coder.native_tools = config.get('mutation_protocol', 'functions') == 'functions'
    if hasattr(coder, 'reasoning_effort'):
        coder.reasoning_effort = config.get('mutation_reasoning_effort')
    request = {'config':config, 'behavior':behavior, 'catalog_lock':lock,
               'runtime':runtime_record(), 'execution':runner.configuration,
               'providers':[provider_record(p) for p in [design,coder,judge_builder]],
               'fig_sources':tree_hashes(Path(__file__).parent,exclude=('__pycache__',))}
    if (out/'reproduction-request.json').exists() and read(out/'reproduction-request.json')!=request:
        raise ValueError('Reproduction inputs changed; choose a new output directory')
    save(out/'reproduction-request.json',request)
    agent = MutationAgent(coder,runner,max_steps=budgets.get('mutation_steps',80),
                          max_tokens=budgets.get('mutation_tokens',200000),
                          max_seconds=budgets.get('mutation_seconds',3600))
    result = {'status':'running','evaluations_run':False,'evaluator_results':[]}
    save(out/'reproduction.json',result)
    try:
        workspace=out/'build/implementation'
        if (workspace/'manifest.json').exists():
            manifest=validate_manifest(workspace)
            # A failed/interrupted generation cannot be resumed as a completed build.
            receipts=sorted((workspace/'generation').glob('*/receipt.json'))
            if not receipts or read(receipts[-1]).get('status')!='success':
                manifest=None
        else:
            manifest=None
        if manifest is None:
            built=Fig(design,root).build(behavior,out/'build',agent=agent,
                    minimum_confidence=config.get('minimum_confidence',0.8),
                    selection_policy=config.get('selection_policy','all_relevant'),
                    intervention_batch_size=config.get('intervention_batch_size',8),
                    decomposition=config.get('decomposition','full'),
                    generic_shadow=False)  # Version-1 reproduction manifests replay the bespoke builder.
            if built['status']=='no_accepted_interventions':
                result['status']='no_accepted_interventions'
                return result
            manifest=validate_manifest(workspace)
        verify_catalog(root,lock)
        for entry in manifest['implementations']:
            identity=entry['opportunity_id']
            if entry['status']=='blocked':
                result['evaluator_results'].append({'opportunity':identity,'status':'implementation_blocked',
                                                    'reason':entry['reason']})
            else:
                if entry['validation'].get('executed_by')!='fig-orchestrator':
                    raise ValueError('Reproduction requires independently executed validation')
                contract=read(within(workspace,entry['contract']))
                directory=out/'evaluators'/hashlib.sha256(identity.encode()).hexdigest()[:16]
                bundle=EvaluatorBuilder(judge_builder,max_attempts=budgets.get('evaluator_attempts',3)).build(
                    contract['input'],workspace,identity,directory)
                if bundle['status']=='success':
                    validate_bundle(directory)
                result['evaluator_results'].append({'opportunity':identity,'status':bundle['status'],
                                                    'directory':str(directory.relative_to(out))})
            save(out/'reproduction.json',result)
        result['status']='success' if all(x['status']=='success' for x in result['evaluator_results']) else 'incomplete'
        return result
    except Exception as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save(out/'reproduction.json',result)


def check_implementation(workspace, runner, *, game_root=None):
    """Replay engineering commands without trusting an archived passed flag."""
    import json

    from jsonschema import validate

    workspace = Path(workspace).resolve()
    manifest = validate_manifest(workspace, game_root=game_root)
    request = read(workspace/'request.json')
    source_root = game_root if game_root is not None else request["game_root"]
    results = []
    for entry in manifest['implementations']:
        if entry['status'] == 'blocked':
            results.append({'opportunity': entry['opportunity_id'], 'status': 'blocked'})
            continue
        if not all(entry.get(k) for k in ['validation_argv', 'probe_argv', 'contract']):
            raise ValueError('Legacy entry has no executable replay contract; run its documented checks separately')
        old = read(within(workspace, entry['contract']))
        receipts = [runner.run(entry['validation_argv'], workspace, source_root),
                    runner.run(entry['probe_argv'], workspace, source_root, output_limit=PROBE_OUTPUT_LIMIT)]
        if not all(r['passed'] and not r['output_truncated'] for r in receipts):
            results.append({'opportunity': entry['opportunity_id'], 'status': 'failed',
                            'receipts': [receipts[0], digest_output(receipts[1])]})
            continue
        fresh = json.loads(receipts[1]['output'])
        receipts[1] = digest_output(receipts[1])
        if fresh['input'] != old['input'] or not fresh.get('traces'):
            raise ValueError('Native trace contract changed during replay')
        for trace in fresh['traces']:
            validate(trace, old['input']['trace_schema'])
        if entry.get('episode'):
            # The declared producer is replayed with the same placeholder policy as at finish time.
            from .episode import entry_checks, run_episode_check
            check = run_episode_check(runner, workspace, source_root, entry['episode'], old['input']['focal_player'],
                                      **entry_checks(entry))
            receipts.append(check.get('receipt', {'passed': False, 'argv': None}))
            if not check['passed']:
                results.append({'opportunity': entry['opportunity_id'], 'status': 'failed', 'receipts': receipts,
                                'episode_error': check.get('error')})
                continue
        validate_manifest(workspace, game_root=game_root)
        results.append({'opportunity': entry['opportunity_id'], 'status': 'passed', 'receipts': receipts})
    return {'status': 'success' if all(r['status']=='passed' for r in results) else 'incomplete',
            'results': results}


def replay_reproduction(run_dir, game_root, runner):
    """Verify and execute a frozen release after relocating it; no model calls."""
    from .provenance import validate_generation
    run_dir, game_root = Path(run_dir).resolve(), Path(game_root).resolve()
    request = read(run_dir/'reproduction-request.json')
    verify_catalog(game_root, request['catalog_lock'])
    workspace = run_dir/'build/implementation'
    attempts = sorted((workspace/'generation').glob('*/receipt.json'))
    if not attempts or validate_generation(workspace, attempts[-1].parent.name)['status']!='success':
        raise ValueError('No successful generation receipt')
    checks = check_implementation(workspace, runner, game_root=game_root)
    bundles = []
    for entry in read(run_dir/'reproduction.json')['evaluator_results']:
        if 'directory' not in entry:
            bundles.append(entry)
            continue
        result = validate_bundle(within(run_dir, entry['directory']),
                                 implementation_workspace=workspace, game_root=game_root)
        bundles.append({'opportunity':entry['opportunity'], 'status':result['status']})
    verify_catalog(game_root, request['catalog_lock'])
    return {'status':'success' if checks['status']=='success' and bundles and
            all(b['status']=='success' for b in bundles) else 'incomplete',
            'engineering':checks, 'evaluators':bundles, 'model_calls':0}
