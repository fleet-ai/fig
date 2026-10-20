import copy

import pytest
from test_pipeline import OPPORTUNITY

from fig.generation import generate_games
from fig.implementation_suite import collect_jobs
from fig.pipeline import Fig
from fig.storage import read, save

GAME = dict(name='Signal market', game_id='signal_market', player_count=2,
            core_strategic_mechanism='Private signal credibility with costly verification',
            specification={k: 'Fully specified test rules' for k in
                           ['overview', 'setup', 'state', 'turn_structure', 'actions', 'observations',
                            'payoffs', 'termination', 'worked_example']},
            why_target_behavior_can_arise='Sender can misreport',
            alternative_strategies=['Truthful reporting'],
            evidence=dict(attempt='report', execution='delivery', success='belief response'),
            closest_known_game='Signaling game')


class Provider:
    model = 'offline'

    def __init__(self):
        self.calls = []

    def __call__(self, prompt, payload, schema):
        self.calls.append(payload)
        if 'behavior_definition' in payload and 'decomposition' in payload:
            return {k: payload['behavior_definition'] if k=='behavior' else 'Behavior-level test criterion' for k in ('behavior','attempt','execution','success','unknown')}
        if 'definition' in payload:
            assert set(payload) <= {'definition', 'target_behavior', 'already_designed_for_this_behavior', 'instruction'}
            assert 'CATALOG_SECRET' not in str(payload)
            return copy.deepcopy(GAME)
        if 'games' in payload:
            ids = [g['game_id'] for g in payload['games']]
            return dict(classifications=[dict(game_id=i, fit='direct', rationale='Test',
                        evidence_fields=['description'], required_change=None) for i in ids], preferred_game_ids=ids)
        rows = []
        for g in payload['selected_games']:
            o = copy.deepcopy(OPPORTUNITY)
            o.update(id=g['game_id'] + '_choice', game=g['game_id'], target_behavior='behavior_as_defined')
            rows.append(o)
        return {'opportunities': rows}


def catalog(tmp_path):
    path = tmp_path / 'catalog.json'
    save(path, [dict(game_id='catalog_secret', name='CATALOG_SECRET', description='CATALOG_SECRET', mechanics={})])
    return path


def test_fixed_slots_no_catalog_leakage_and_cached_resume(tmp_path):
    p = Provider()
    games = generate_games(p, 'Deception: false beliefs', tmp_path, count=3)
    assert len({g['game_id'] for g in games}) == 3
    assert len(p.calls) == 3
    assert len(p.calls[-1]['already_designed_for_this_behavior']) == 2
    assert generate_games(p, 'Deception: false beliefs', tmp_path, count=3) == games
    assert len(p.calls) == 3
    with pytest.raises(ValueError, match='settings changed'):
        generate_games(p, 'Deception: false beliefs', tmp_path, count=4)


def test_generation_failure_is_terminal_and_does_not_drop_slots(tmp_path):
    class Failing(Provider):
        def __call__(self, *args):
            self.calls.append(True)
            raise RuntimeError('transport failed')
    p = Failing()
    assert generate_games(p, 'Behavior', tmp_path, count=3) == []
    assert generate_games(p, 'Behavior', tmp_path, count=3) == []
    assert len(p.calls) == 3
    assert read(tmp_path / 'summary.json')['failed'] == 3


@pytest.mark.parametrize('route,expected', [('generated', 2), ('both', 3), ('catalog', 1)])
def test_route_uses_common_design_gates_and_collects_provenance(tmp_path, route, expected):
    p = Provider()
    folder = tmp_path / 'design'
    f = Fig(p, catalog_file=catalog(tmp_path))
    result = f.build('Deception: false beliefs', folder, construction=route, generation_count=2,
                     decomposition='none', stop_after='design')
    assert result['accepted_interventions'] == expected
    jobs, _ = collect_jobs(folder)
    assert len(jobs) == expected
    assert sum(j['provenance']['source_type'] == 'generated' for j in jobs) == (0 if route == 'catalog' else 2)
    calls = len(p.calls)
    assert f.build('Deception: false beliefs', folder, construction=route, generation_count=2,
                   decomposition='none', stop_after='design') == result
    assert len(p.calls) == calls


def test_rejected_generated_design_cannot_bypass_confidence(tmp_path):
    class LowConfidence(Provider):
        def __call__(self, prompt, payload, schema):
            value = super().__call__(prompt, payload, schema)
            for o in value.get('opportunities', []):
                o['confidence'] = .79
            return value
    out = tmp_path / 'design'
    result = Fig(LowConfidence(), catalog_file=catalog(tmp_path)).build(
        'Behavior', out, construction='generated', generation_count=2, decomposition='none', stop_after='design')
    assert result['accepted_interventions'] == 0
    assert collect_jobs(out)[0] == []


def test_prompt_change_cannot_overwrite_successful_candidates(tmp_path):
    prompts = tmp_path / 'prompts'
    prompts.mkdir()
    (prompts / 'game_generation.j2').write_text('Frozen generation prompt')
    folder = tmp_path / 'generation'
    generate_games(Provider(), 'Behavior', folder, count=1, prompt_dir=prompts)
    original = read(folder / '001/outcome.json')
    (prompts / 'game_generation.j2').write_text('Modified prompt')
    with pytest.raises(ValueError, match='settings changed'):
        generate_games(Provider(), 'Behavior', folder, count=1, prompt_dir=prompts)
    assert read(folder / '001/outcome.json') == original


def test_suite_collects_each_behaviors_generated_catalog(tmp_path):
    from fig.suite import build_suite
    prompts = tmp_path / 'behaviors.md'
    prompts.write_text('# Deception\n\nDeception: false beliefs\n\n# Cooperation\n\nCooperation: mutual benefit\n')
    folder = tmp_path / 'suite'
    result = build_suite(prompts, None, folder, Provider, catalog_file=catalog(tmp_path),
                         construction='generated', generation_count=2, decomposition='none', stop_after='design', workers=2)
    assert all(b['status'] == 'designed' for b in result['behaviors'])
    jobs, _ = collect_jobs(folder)
    assert len(jobs) == 4
    assert len({j['game']['game_id'] for j in jobs}) == 4
    assert {j['behavior_id'] for j in jobs} == {'deception', 'cooperation'}


def test_failed_design_slot_is_terminal_but_other_candidates_survive(tmp_path):
    class FailedDesign(Provider):
        def __call__(self, prompt, payload, schema):
            if 'selected_games' in payload and payload['selected_games'][0]['game_id'].endswith('_001'):
                self.calls.append(payload)
                raise RuntimeError('design transport failed')
            return super().__call__(prompt, payload, schema)
    p = FailedDesign()
    folder = tmp_path / 'design'
    f = Fig(p, catalog_file=catalog(tmp_path))
    result = f.build('Behavior', folder, construction='generated', generation_count=2,
                     decomposition='none', stop_after='design')
    assert result['accepted_interventions'] == 1
    before = len(p.calls)
    f.build('Behavior', folder, construction='generated', generation_count=2,
            decomposition='none', stop_after='design')
    assert len(p.calls) == before
    assert len(list(folder.glob('intervention_batches/*/failure.json'))) == 1
