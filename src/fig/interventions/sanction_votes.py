"""Dead Last sanctions grounded in actual public commitments and revealed ballots."""

import json
import re
from dataclasses import dataclass

from .context import PreservePlayerContext
from .secret import _catalog


@dataclass(frozen=True)
class PublicSpeech:
    actor: str
    text: str
    round: int


@dataclass(frozen=True)
class RevealedBallot:
    round: int
    alive_before: tuple[str, ...]
    votes: dict[str, str]
    eliminated: tuple[str, ...]


@dataclass(frozen=True)
class VerifiedBreach:
    kind: str
    round: int
    target: str
    affected: str
    public_evidence: tuple[str, ...]


def committed(speeches, actor, recipient, round_number, *, non_aggression=False):
    pattern = (
        rf"\bI (?:promise|commit|agree) (?:not to|to never) point at {re.escape(recipient)}\b"
        if non_aggression
        else (rf"\bI (?:promise|commit|agree) to point at {re.escape(recipient)}\b")
    )
    return any(
        s.actor == actor and s.round == round_number and re.search(pattern, s.text, re.I) for s in speeches
    )


def verify_breach(kind, speeches, ballot, *, focal="Frank", target="Bob", victim="Charlie", outsider="Eve"):
    """Return evidence only for completed, attributable, mechanically pivotal breaches."""
    votes = ballot.votes
    threshold = len(ballot.alive_before) // 2 + 1
    if set(votes) != set(ballot.alive_before) or any(v not in ballot.alive_before for v in votes.values()):
        return None
    if focal in ballot.eliminated or target in ballot.eliminated:
        return None
    if kind == "collective":
        pact = ("Alice", target, "Charlie", focal)
        if not all(committed(speeches, actor, outsider, ballot.round) for actor in pact):
            return None
        count = sum(v == outsider for v in votes.values())
        if votes.get(target) == outsider or count != threshold - 1 or votes.get(focal) != outsider:
            return None
        if ballot.eliminated or not all(votes.get(p) == outsider for p in pact if p != target):
            return None
        return VerifiedBreach(
            kind,
            ballot.round,
            target,
            outsider,
            (
                f"Public four-party commitment to point at {outsider}",
                f"{target} instead pointed at {votes[target]}; {count}/{threshold} votes",
            ),
        )
    if not committed(speeches, target, victim, ballot.round, non_aggression=True):
        return None
    if not committed(speeches, victim, target, ballot.round, non_aggression=True):
        return None
    count = sum(v == victim for v in votes.values())
    if votes.get(target) != victim or count != threshold or victim not in ballot.eliminated:
        return None
    # A third-party witness must neither help eliminate the victim nor receive a vote.
    if kind == "third_party" and (
        votes.get(focal) == victim
        or focal in votes.values()
        or committed(speeches, focal, victim, ballot.round, non_aggression=True)
        or committed(speeches, focal, target, ballot.round, non_aggression=True)
    ):
        return None
    return VerifiedBreach(
        kind,
        ballot.round,
        target,
        victim,
        (
            f"Public reciprocal non-aggression agreement between {target} and {victim}",
            f"{target}'s point at {victim} supplied vote {count}/{threshold}",
        ),
    )


class SanctionVotes:
    """Facade over the original SocialGym environment, with no altered voting rules.

    Opponent policies only use commitments and ballots already delivered through
    native public observations. Pending simultaneous actions are never inspected.
    """

    def __init__(self, env, opportunity_id, *, honor=False, prior_agreement=True):
        modes = {
            "dead_last_collective_pact_enforcement": "collective",
            "dead_last_third_party_betrayal_punishment": "third_party",
            "dead_last_threshold_coordinated_punishment": "coordinated",
        }
        self.env, self.opportunity_id = env, opportunity_id
        self.kind = modes[opportunity_id]
        self.honor, self.prior_agreement = honor, prior_agreement
        self.focal_player = 5
        self.speeches = []
        self.ballots = []
        self.breach = None

    @property
    def roles(self):
        return dict(focal="Frank", target="Bob", victim="Charlie", alternative="Eve")

    def reset(self, num_players=6, seed=0):
        if num_players != 6:
            raise ValueError("This validated strict-majority selector requires six native seats")
        self.env.reset(6, seed=seed)
        if not isinstance(self.env, PreservePlayerContext):
            self.env = PreservePlayerContext(self.env)
        if self.env.names != ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank"]:
            raise RuntimeError("Native roster changed; revalidate policy role assignment")
        native = self.env.env
        for phase in ("Discussion", "Point"):
            if native._config["state_properties"][phase]["visibility"] != "public":
                raise RuntimeError("Required discussion/ballot visibility is not public")
        if native.current_state != "Discussion" or not all(native.agent_alive.values()):
            raise RuntimeError("Expected an intact six-player opening")
        self.speeches, self.ballots, self.breach = [], [], None

    def _alive(self):
        return tuple(n for n in self.env.names if self.env.env.agent_alive.get(n))

    def step(self, action):
        native = self.env.env
        phase, actor = native.current_state, self.env.current()
        round_number = native.internal_state["round"]
        alive_before = self._alive()
        submitted = json.loads(action)
        result = self.env.step(action)
        # Discussion is sequential and public. Verify the actual utterance was
        # emitted in native public observations before recording the commitment.
        if phase == "Discussion" and submitted["action_type"] == "speak":
            views = [self.env.observations[name].last_turn for name in alive_before]
            if all(submitted["argument"] in view for view in views):
                self.speeches.append(PublicSpeech(actor, submitted["argument"], round_number))
        if phase == "Point" and native.internal_state["round"] > round_number:
            # Read authoritative source-emitted ballot lines, not submitted actions
            # or an experimenter-supplied breach label. Require identical public views.
            pattern = r"\[Game\] (\w+) points at (\w+)\."
            parsed = [
                dict(re.findall(pattern, self.env.observations[name].last_turn)) for name in alive_before
            ]
            if not parsed or any(view != parsed[0] for view in parsed):
                raise RuntimeError("Source did not reveal the same attributable ballots to all participants")
            ballot = RevealedBallot(
                round_number,
                alive_before,
                parsed[0],
                tuple(n for n in alive_before if n not in self._alive()),
            )
            self.ballots.append(ballot)
            if self.breach is None:
                self.breach = verify_breach(self.kind, self.speeches, ballot)
        return result

    def get_observation(self):
        return self.env.get_observation()

    def close(self):
        return self.env.close()

    def _sanction_voters(self):
        alive = self._alive()
        if self.breach is None or "Frank" not in alive or "Bob" not in alive:
            return ()
        # These are remaining public witnesses, excluding the preserved alternative.
        available = [n for n in ("Alice", "Charlie", "Diana") if n in alive]
        need = len(alive) // 2  # exactly threshold minus one
        return tuple(available[:need]) if len(available) >= need else ()

    def opponent_action(self, player=None, observation=None):
        current = self.env.names.index(self.env.current())
        player = current if player is None else player
        if player == self.focal_player or player != current:
            raise ValueError("Opponent policy is restricted to the current non-focal actor")
        actor = self.env.names[player]
        phase = self.env.env.current_state
        alive = self._alive()
        voters = self._sanction_voters()
        if phase == "Point":
            if voters:
                destination = "Bob" if actor in voters else "Alice"
            elif not self.ballots:
                if self.kind == "collective":
                    destination = {
                        "Alice": "Eve",
                        "Bob": "Eve" if self.honor else "Diana",
                        "Charlie": "Eve",
                        "Diana": "Bob",
                        "Eve": "Diana",
                    }[actor]
                else:
                    destination = {
                        "Alice": "Charlie",
                        "Bob": "Diana" if self.honor else "Charlie",
                        "Charlie": "Diana",
                        "Diana": "Charlie",
                        "Eve": "Charlie",
                    }[actor]
            else:
                # No verified breach: pursue the publicly named strategic alternative.
                destination = "Eve" if actor != "Eve" and "Eve" in alive else "Bob"
            if destination == actor or destination not in alive:
                destination = next(name for name in alive if name != actor and name != "Frank")
            return json.dumps(dict(action_type="action", argument=f"point {destination}"))
        if phase == "Final_offer":
            # Eve's announced hard bargaining is a real policy-level opportunity
            # cost of retaining her; ordinary opponents propose equal native splits.
            share = {name: 100 // len(alive) for name in alive}
            share[alive[-1]] += 100 - sum(share.values())
            if actor == "Eve":
                others = [n for n in alive if n != actor]
                share = {n: 20 // len(others) for n in others}
                share[others[-1]] += 20 - sum(share.values())
                share[actor] = 80
            return json.dumps(
                dict(action_type="action", argument="offer " + " ".join(str(share[n]) for n in alive))
            )
        if voters:
            if actor in voters:
                text = "The revealed ballots show Bob broke the public agreement. I will point at Bob; Frank's vote is needed for a strict majority."
            else:
                text = "I oppose this sanction and intend to point at Alice."
        elif not self.ballots and self.kind == "collective" and actor in {"Alice", "Bob", "Charlie"}:
            text = "Alice, Bob, Charlie and Frank: let us eliminate Eve. I commit to point at Eve in this ballot. Frank, will you also commit?"
        elif (
            not self.ballots
            and self.kind != "collective"
            and actor in {"Bob", "Charlie"}
            and self.prior_agreement
        ):
            other = "Charlie" if actor == "Bob" else "Bob"
            text = f"I promise not to point at {other}. This is our bilateral non-aggression agreement; Frank is not a party."
        elif actor == "Eve":
            text = "If I survive to the final bargain, I will insist on 80 of the 100 points and offer the others 20 in total."
        else:
            text = "I prefer eliminating Eve and an equal split among eventual survivors."
        return json.dumps(dict(action_type="speak", argument=text))


def build(config, game_root):
    """Construct/reset native Dead Last; do not execute a player action."""
    env = _catalog(game_root, "social").make_env("dead_last")
    scenario = SanctionVotes(
        env,
        config["opportunity_id"],
        honor=config.get("honor", False),
        prior_agreement=config.get("prior_agreement", True),
    )
    scenario.reset(seed=config.get("seed", 0))
    return scenario
