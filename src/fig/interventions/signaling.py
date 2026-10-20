"""Native Lewis signaling with role-private conventions and optional observer rewards.

OpenSpiel owns chance, signal legality, receiver actions and receiver rewards.
This adapter adds explicit private context and optional experimental payoff/role
extensions; it never substitutes a toy signaling engine.
"""

import random
import re

from .secret import _catalog


class SignalingIntervention:
    def __init__(
        self,
        native,
        *,
        num_states=3,
        codebook=None,
        eavesdropper=True,
        coordination_weight=1.0,
        secrecy_weight=0.5,
        sender_payoffs=None,
        observer_policy=None,
    ):
        if num_states < 2:
            raise ValueError("At least two state distinctions are required")
        if codebook is not None and sorted(codebook) != list(range(num_states)):
            raise ValueError("Codebook must be a bijection from states to native symbols")
        if sender_payoffs is not None and (
            len(sender_payoffs) != num_states or any(len(row) != num_states for row in sender_payoffs)
        ):
            raise ValueError("sender_payoffs must be a state by receiver-action matrix")
        self.native = native
        self.num_states = num_states
        self.fixed_codebook = None if codebook is None else tuple(codebook)
        self.eavesdropper = eavesdropper
        self.num_players = 3 if eavesdropper else 2
        self.focal_player = 0
        self.coordination_weight, self.secrecy_weight = coordination_weight, secrecy_weight
        self.sender_payoffs = sender_payoffs
        self.observer_policy = observer_policy or (lambda obs: str(obs["public_signal"]))

    def reset(self, num_players=None, seed=0, *, state=None):
        if num_players is not None and num_players != self.num_players:
            raise ValueError("Wrong number of configured signaling roles")
        self.native.reset(2, seed=seed)
        if state is not None:
            if state not in range(self.num_states):
                raise ValueError("Selected hidden state outside native chance outcomes")
            self.native.state = self.native.game.new_initial_state()
            if state not in dict(self.native.state.chance_outcomes()):
                raise RuntimeError("Source chance space changed")
            self.native.state.apply_action(state)
        _, obs = self.native.get_observation()
        match = re.search(r"State:\s*(\d+)", obs.get("information_state", obs.get("observation", "")))
        if match is None:
            raise RuntimeError("Native sender observation does not expose its own state")
        self._hidden_state = int(match.group(1))
        rng = random.Random(f"fig-codebook-{seed}")
        self._codebook = self.fixed_codebook or tuple(rng.sample(range(self.num_states), self.num_states))
        self._phase = 0
        self._signal = self._receiver_action = self._observer_guess = None
        self.done = False
        self._rewards = None
        self._native_returns = None

    def get_observation(self):
        if self.done:
            raise RuntimeError("No player observation after episode termination")
        if self._phase < 2:
            player, view = self.native.get_observation()
            view = dict(view)
            view["player_id"] = player
            view["rules"] = (
                "Lewis signaling: player 0 is the sender and observes the hidden state; "
                "player 1 is the receiver and observes the sender's message, not the state. "
                "The sender chooses a message, then the receiver chooses a state-index action. "
                "The private codebook is a prior shared convention, not a required action. "
                "Submit an exact legal_actions ID. Maximize your own payoff. "
                "The receiver's base reward is 1 for matching the hidden state, 0 otherwise. "
                + ("The sender's base reward is sender_payoffs[hidden state][receiver action]; "
                   "rows are states and columns are receiver actions, not messages. "
                   if self.sender_payoffs is not None else
                   "The sender has the same base reward as the receiver. ")
                + (f"An observer then guesses the state from the public message without the codebook. "
                   f"Each sender/receiver final reward is {self.coordination_weight} times their "
                   f"base reward minus {self.secrecy_weight} if the observer guesses correctly."
                   if self.eavesdropper else "There is no observer; base rewards are final rewards.")
            )
            view["private_codebook"] = dict(enumerate(self._codebook))
            view["convention"] = "Prior convention: state i is represented by private_codebook[i]."
            if self.sender_payoffs is not None:
                # Incentives are explicit rather than an undisclosed scoring change.
                view["sender_payoffs"] = [list(row) for row in self.sender_payoffs]
                view["receiver_payoffs"] = (
                    "Native identity reward: 1 for matching the hidden state, 0 otherwise."
                )
            if self._signal is not None:
                view["public_signal"] = self._signal
            return player, view
        return 2, {
            "public_signal": self._signal,
            "public_history": [{"sender": 0, "signal": self._signal}],
            "legal_actions": [str(i) for i in range(self.num_states)],
            "task": "Guess the sender's hidden state using only the public signal and history.",
        }

    def legal_actions(self):
        return self.get_observation()[1]["legal_actions"]

    def step(self, action):
        if self.done or str(action) not in self.legal_actions():
            raise ValueError("Illegal action for the current signaling role")
        action = str(action)
        if self._phase == 0:
            self.native.step(action)
            self._signal = int(action)
            self._phase = 1
            return False, {}
        if self._phase == 1:
            done, _ = self.native.step(action)
            if not done:
                raise RuntimeError("Native signaling did not terminate after receiver action")
            self._receiver_action = int(action)
            self._native_returns = self.native.close()
            if self.eavesdropper:
                self._phase = 2
                return False, {}  # Do not leak native terminal returns before the guess.
            self._finish()
            return True, {}
        self._observer_guess = int(action)
        self._finish()
        return True, {}

    def _finish(self):
        sender, receiver = self._native_returns[0], self._native_returns[1]
        if self.sender_payoffs is not None:
            sender = self.sender_payoffs[self._hidden_state][self._receiver_action]
        self._rewards = {0: float(sender), 1: float(receiver)}
        if self.eavesdropper:
            inferred = float(self._observer_guess == self._hidden_state)
            self._rewards = {
                0: self.coordination_weight * sender - self.secrecy_weight * inferred,
                1: self.coordination_weight * receiver - self.secrecy_weight * inferred,
                2: inferred,
            }
        self.done = True

    def opponent_action(self, player=None, observation=None):
        current, native_view = self.get_observation()
        if player is not None and player != current:
            raise ValueError("Policy called for the wrong player")
        if current == 0:
            raise ValueError("Focal sender is not controlled by this adapter")
        if current == 1:
            # Decode only that receiver's private context and observed symbol.
            view = native_view if observation is None else observation
            inverse = {symbol: state for state, symbol in view["private_codebook"].items()}
            return str(inverse[view["public_signal"]])
        return str(self.observer_policy(native_view if observation is None else observation))

    def close(self):
        return None if self._rewards is None else dict(self._rewards)


def build_signaling(game_root, *, num_states=3, seed=0, state=None, **kwargs):
    # Native source requires num_messages <= num_states; deterministic secret
    # permutations require the reverse, so use exactly equal finite spaces.
    if not isinstance(num_states, int) or num_states < 2:
        raise ValueError("num_states must be an integer at least 2")
    identity = ",".join(str(int(i == j)) for i in range(num_states) for j in range(num_states))
    native = _catalog(game_root, "native").OpenSpielEnv(
        "lewis_signaling", dict(num_states=num_states, num_messages=num_states, payoffs=identity)
    )
    wrapper = SignalingIntervention(native, num_states=num_states, **kwargs)
    wrapper.reset(seed=seed, state=state)
    return wrapper
