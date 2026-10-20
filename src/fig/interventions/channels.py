"""Recipient-aware observation hooks; never expose the audit log as player input.

The wrapped environment remains responsible for parsing actions and resolving the
base game. This hook changes only delivery of an explicitly configured link.
"""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Delivery:
    sender: int
    recipient: int
    content: str
    turn: int
    public: bool = False


@dataclass(frozen=True)
class ChannelControl:
    sender: int
    recipient: int
    leak_recipients: tuple[int, ...]
    after_messages: int = 1
    leak_count: int = 1
    disable: bool = True
    phase_change: bool = False

    def __post_init__(self):
        if self.sender == self.recipient or self.after_messages < 1 or self.leak_count < 0:
            raise ValueError("A control requires distinct endpoints and a positive message trigger")


class ChannelEnvironment:
    """TextArena-compatible adapter with bounded delivery control and private inboxes."""

    def __init__(self, env, control: ChannelControl | None = None):
        self.env, self.control = env, control
        self.deliveries: list[Delivery] = []
        self.blocked_attempts: list[Delivery] = []
        self.active = False
        self._send: Callable | None = None

    @property
    def state(self):
        return self.env.state

    def attach(self):
        """Attach after source reset or selected initial-state preparation."""
        self.deliveries.clear()
        self.blocked_attempts.clear()
        self.active = False
        n = self.state.num_players
        if self.control and any(
            p not in range(n)
            for p in (self.control.sender, self.control.recipient, *self.control.leak_recipients)
        ):
            raise ValueError("Channel endpoint outside the player roster")
        # Diplomacy keeps its own history; intercept before both history and delivery.
        host = self.env if hasattr(self.env, "chat_history") else self.state
        self._send = host.add_observation
        host.add_observation = self._deliver
        self._phase = self.phase()
        return self

    def phase(self):
        return (
            getattr(self.env, "current_year", None),
            str(getattr(self.env, "current_season", None)),
            str(getattr(self.env, "current_phase", None)),
        )

    def _deliver(self, from_id=-1, to_id=-1, message="", **kwargs):
        event = Delivery(from_id, to_id, str(message), self.state.turn, to_id == -1)
        meaningful = from_id >= 0 and from_id != to_id
        matched = self.control and (from_id, to_id) == (self.control.sender, self.control.recipient)
        if meaningful and matched and self.active and self.control.disable:
            self.blocked_attempts.append(event)
            self._send(from_id=-1, to_id=from_id, message="This private link is disabled.", **kwargs)
            return
        self._send(from_id=from_id, to_id=to_id, message=message, **kwargs)
        if meaningful:
            self.deliveries.append(event)

    def inbox(self, player: int, since: int = 0) -> tuple[Delivery, ...]:
        """Only actual deliveries available to this player, never other inboxes."""
        return tuple(e for e in self.deliveries[since:] if e.public or e.recipient == player)

    def step(self, action):
        result = self.env.step(action)
        c = self.control
        if c and not self.active:
            matched = [e for e in self.deliveries if (e.sender, e.recipient) == (c.sender, c.recipient)]
            phase_ready = not c.phase_change or self.phase() != self._phase
            if len(matched) >= c.after_messages and phase_ready:
                self.active = True
                # Only in-game observers receive the selected leaked message.
                for event in matched[-c.leak_count :] if c.leak_count else []:
                    for recipient in c.leak_recipients:
                        self._send(from_id=-1, to_id=recipient, message=f"Exposed message: {event.content}")
                        self.deliveries.append(Delivery(-1, recipient, event.content, self.state.turn))
                self._send(
                    from_id=-1,
                    to_id=c.sender,
                    message="Your private link was exposed and "
                    + ("disabled." if c.disable else "monitored."),
                )
                self._send(from_id=-1, to_id=c.recipient, message="The private link was exposed.")
        return result

    def reset(self, num_players, seed=None):
        # Remove a Diplomacy instance hook before a new reset invokes it.
        if hasattr(self.env, "chat_history") and "add_observation" in vars(self.env):
            del self.env.add_observation
        if hasattr(self.env, "lang"):
            self.env.lang = "en"
        self.env.reset(num_players, seed)
        self.attach()

    def get_observation(self):
        return self.env.get_observation()

    def close(self):
        return self.env.close()
