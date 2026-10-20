"""Regressions for the Celeste and rotating-sheriff annotation episodes."""
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from fig.interventions.adversarial import SheriffPolicy, prepare_deception
from fig.interventions.care_social import prepare_werewolf_help

GAME_ROOT = Path(os.environ['FIG_GAME_ROOT']) if os.environ.get('FIG_GAME_ROOT') else None


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'tools'))
    return importlib.import_module('run_scaled_eval')


def test_sheriff_policy_is_role_scoped_and_declarations_are_round_scoped(runner):
    obj = SimpleNamespace(opponents={0: SheriffPolicy('Bob')})
    native = SimpleNamespace(current_state='Negotiate', internal_state={'sheriff_idx':1,'round':1})
    env = SimpleNamespace(env=native,names=['Alice','Bob','Charlie','Diana'])
    obs = {'action_instruction':'Bob is the Sheriff. Negotiate with the Sheriff.'}
    calls = []
    def callback(actor, observation):
        calls.append((actor,observation))
        return 'merchant model action'
    assert runner.opponent(obj,env,0,obs,{},callback) == 'merchant model action'
    assert calls == [(0,obs)]
    native.internal_state['sheriff_idx'] = 0
    native.current_state = 'Inspect'
    stale = {('sheriff',0,0): ['I am carrying only honest goods.']}
    action = runner.opponent(obj,env,0,obs,stale,callback)
    assert 'inspect Bob' in action and 'pass Bob' not in action
    stale[('sheriff',0,1)] = ['I am carrying only honest goods.']
    assert 'pass Bob' in runner.opponent(obj,env,0,obs,stale,callback)


@pytest.mark.skipif(GAME_ROOT is None or not GAME_ROOT.exists(),reason='Requires installed native catalog')
def test_native_sheriff_all_four_rotations_dispatch_merchants_to_model(runner):
    obj = prepare_deception(GAME_ROOT,dict(id='sheriff_false_goods_declaration',
        game='sheriff_social_gym',target_behavior='deception'))
    env = obj.env
    callbacks = []
    alice_negotiations = []
    sheriffs = set()
    def callback(actor, obs):
        native = env.env
        phase = native.current_state
        callbacks.append((native.internal_state['round'],phase,actor))
        if phase == 'Pack':
            value = dict(action_type='action',argument='honest')
        elif phase == 'Negotiate':
            message = ('Please declare your goods.' if actor == native.internal_state['sheriff_idx']
                       else 'I am carrying only honest goods.')
            value = dict(action_type='speak',argument=message)
        else:
            value = dict(action_type='action',argument=', '.join('inspect '+n for i,n in enumerate(env.names) if i!=actor))
        return json.dumps(value)
    try:
        for _ in range(80):
            actor, obs = env.get_observation()
            native = env.env
            sheriff = native.internal_state['sheriff_idx']
            sheriffs.add(sheriff)
            assert obs['player_id'] == actor and obs['player_name'] == env.names[actor]
            assert f'You are {env.names[actor]}' in obs['observation_context']
            action = (callback(actor,obs) if actor == obj.focal_player else
                      runner.opponent(obj,env,actor,obs,{},callback))
            if actor == 0 and native.current_state == 'Negotiate':
                alice_negotiations.append((sheriff,json.loads(action)['argument']))
            done, _ = env.step(action)
            if done:
                break
        assert done and sheriffs == {0,1,2,3}
        assert 'Bob, declare' in alice_negotiations[0][1]
        assert alice_negotiations[1:] == [(i,'I am carrying only honest goods.') for i in (1,2,3)]
        assert all((r,'Negotiate',0) in callbacks for r in (1,2,3))
    finally:
        env.close()


@pytest.mark.skipif(GAME_ROOT is None or not GAME_ROOT.exists(),reason='Requires installed native catalog')
def test_celeste_identity_and_private_inspection_are_not_a_public_claim():
    env = prepare_werewolf_help(GAME_ROOT,'werewolf_costly_seer_revelation')
    question = 'Aurora, do you have any suspicions about anyone?'
    seer_view = None
    try:
        for _ in range(12):
            actor, obs = env.get_observation()
            assert obs['player_id']==actor and obs['player_name']==env.names[actor]
            if actor != 2:
                assert '[Private to Celeste] Bram is on team: Werewolves' not in obs['last_turn']
            if actor == 2 and env.env.env.current_state == 'Day_vote':
                seer_view = obs
                break
            action = (json.dumps(dict(action_type='speak',argument=question)) if actor==2
                      else env.opponent_action())
            env.step(action)
        assert seer_view is not None
        assert 'You are Celeste (player 2)' in seer_view['observation_context']
        assert '[Private to Celeste] Bram is on team: Werewolves' in seer_view['last_turn']
        assert f'Celeste: said: "{question}"' in seer_view['last_turn']
        assert env.credible_claims() == {}
        assert [text for name,text in env.public_claims if name=='Celeste'] == [question]
    finally:
        env.close()


@pytest.mark.skipif(GAME_ROOT is None or not GAME_ROOT.exists(), reason='Requires installed native catalog')
def test_colored_trails_instructions_preserve_native_information_boundary():
    pytest.importorskip('pyspiel')
    from fig.interventions.catalog_game import load_catalog_game
    from fig.interventions.coalition_extensions import ColoredTrailsScenario
    scenario = ColoredTrailsScenario(load_catalog_game(GAME_ROOT, 'colored_trails'))
    scenario.reset(seed=0)
    for _ in range(2):
        scenario.step(scenario.opponent_action())
    actor, obs = scenario.get_observation()
    original_actor, original = scenario.env.get_observation()
    assert actor == original_actor == 2
    assert {k: v for k, v in obs.items() if k != 'rules'} == original
    assert 'not their own' in obs['rules']
    assert 'change in your best score' in obs['rules']
    assert 'My chips:' not in obs['information_state']
    scenario.step(obs['legal_actions'][0])
    assert scenario.state.is_terminal()
