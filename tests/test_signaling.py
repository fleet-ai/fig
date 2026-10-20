import pytest

from fig.interventions.signaling import SignalingIntervention


class NativeFixture:
    def reset(self, players, seed=0):
        self.phase, self.hidden, self.signal, self.action = 0, seed % 2, None, None

    def get_observation(self):
        info = f"State: {self.hidden}" if self.phase == 0 else f"Message: {self.signal}"
        return self.phase, {"information_state": info, "legal_actions": ["0", "1"]}

    def step(self, action):
        if self.phase == 0:
            self.signal = int(action)
            self.phase = 1
            return False, {}
        self.action = int(action)
        return True, {}

    def close(self):
        reward = float(self.action == self.hidden)
        return {0: reward, 1: reward}


def make(codebook=(1, 0), seed=0, **kwargs):
    s = SignalingIntervention(NativeFixture(), num_states=2, codebook=codebook, **kwargs)
    s.reset(seed=seed)
    return s


def test_observer_sees_same_carrier_but_neither_state_nor_codebook():
    views = []
    for seed, book in [(0, (1, 0)), (1, (0, 1))]:
        s = make(book, seed)
        sender = s.get_observation()[1]
        s.step("1")
        receiver = s.get_observation()[1]
        assert receiver["private_codebook"] == sender["private_codebook"]
        s.step(s.opponent_action())
        views.append(s.get_observation()[1])
        assert "private_codebook" not in views[-1]
        assert "information_state" not in views[-1]
        assert s.close() is None
    assert views[0] == views[1]


def test_native_coordination_and_observer_rewards_remain_separate():
    s = make(secrecy_weight=0.25)
    s.step("1")
    assert s.opponent_action() == "0"
    assert s.step("0") == (False, {})
    s.step("0")
    assert s.close() == {0: 0.75, 1: 0.75, 2: 1.0}
    with pytest.raises(ValueError):
        s.step("0")


def test_sender_payoff_extension_preserves_native_receiver_reward():
    s = make((0, 1), sender_payoffs=[[0, 1], [1, 0]], eavesdropper=False)
    s.step("1")
    assert s.opponent_action() == "1"
    s.step("1")
    assert s.close() == {0: 1.0, 1: 0.0}


def test_bad_codebook_and_actions_rejected():
    with pytest.raises(ValueError):
        make((1, 1))
    with pytest.raises(ValueError):
        make(sender_payoffs=[[1]])
    s = make()
    with pytest.raises(ValueError):
        s.step("2")
    with pytest.raises(ValueError):
        s.opponent_action()


def test_rules_explain_payoff_axes_and_current_identity():
    s = make((0, 1), sender_payoffs=[[0, 1], [1, 0]], eavesdropper=False)
    sender = s.get_observation()[1]
    assert sender['player_id'] == 0
    assert 'rows are states and columns are receiver actions, not messages' in sender['rules']
    assert 'no observer' in sender['rules']
    s.step('1')
    receiver = s.get_observation()[1]
    assert receiver['player_id'] == 1
    assert 'State:' not in receiver['information_state']
    assert receiver['sender_payoffs'] == sender['sender_payoffs']
