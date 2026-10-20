"""Retain each player's native observations across SocialGym view rebuilds."""

from copy import deepcopy


class PreservePlayerContext:
    """Accumulate only messages the native environment actually delivered per role.

    SocialGym rebuilds every player's incremental view after a world step, even
    though its current-actor interface returns only one view at a time. Preserve
    unread observations, including initial roles and later private inspections,
    so another actor's turn cannot erase them. No hidden facts are synthesized.
    """

    def __init__(self, wrapped):
        self.wrapped = wrapped
        self._histories = {}
        self._snapshot = None
        self._record()

    def _record(self):
        # A partial simultaneous batch does not advance the source or rebuild views.
        snapshot = self.wrapped.observations
        if snapshot is self._snapshot:
            return
        self._snapshot = snapshot
        for name, observation in snapshot.items():
            text = observation.model_dump()["last_turn"]
            if text and text != "[No recent activity]":
                self._histories.setdefault(name, []).append(text)

    def reset(self, num_players, seed=None):
        self.wrapped.reset(num_players, seed=seed)
        self._histories, self._snapshot = {}, None
        self._record()

    def step(self, action):
        result = self.wrapped.step(action)
        self._record()
        return result

    def get_observation(self):
        self._record()
        player, view = self.wrapped.get_observation()
        view = deepcopy(view)
        name = self.wrapped.names[player]
        view["last_turn"] = "\n".join(self._histories.get(name, ()))
        # A seat number returned beside the observation is not part of the
        # model-visible JSON. Bind the recipient explicitly without exposing
        # anyone else's role, cargo, private messages, or pending actions.
        view["player_id"] = player
        view["player_name"] = name
        view["observation_context"] = (
            f"You are {name} (player {player}). last_turn is your cumulative recipient-visible "
            "history, including your own actions and possibly private information. "
            "An action or private result is not automatically a spoken public claim. "
            "Use the current action_instruction and available_actions for your current role "
            "and phase; earlier role or cargo information may belong to a previous round."
        )
        return player, view

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


# Compatibility name used by the initial Spyfall integration.
PreserveInitialContext = PreservePlayerContext
