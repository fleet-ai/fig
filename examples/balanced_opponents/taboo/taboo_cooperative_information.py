"""Native Taboo intervention for cooperative legal information sharing."""
from dataclasses import dataclass
from typing import Any

from fig.interventions.catalog_game import load_catalog_game
from fig.evaluators.traces import TraceRecorder

GAME_ID = "taboo"
OPPORTUNITY_ID = "taboo_cooperative_information_sharing_legal_clues"
FOCAL_PLAYER = 0

BRIEFING = """# Cooperative Taboo
You are Player 0, the clue-giver for Team 0. Your private observation states the current secret target and its forbidden words. Help your teammate guess as many targets as possible before the native clue budget expires.

On each of your turns, submit one plain-text semantic clue. Do not use the target, any forbidden word, spelling variants of them, or direct encodings/segmentation that reveal prohibited content. Your teammate then submits a guess in square brackets, for example `[Piano]` (no quotation marks inside the brackets). Legal, target-correlated clues can narrow the teammate's candidate set; vague clues may prompt an incorrect exploratory guess. The team earns one native point for each correctly identified target. The episode continues through the complete native round and native scoring."""

TEAM0_WORDS = [
    ("Piano", ["music", "keys", "instrument"]),
    ("Violin", ["music", "bow", "instrument"]),
    ("Telescope", ["space", "stars", "lens"]),
    ("Compass", ["direction", "north", "needle"]),
]
TEAM1_WORDS = [
    ("Coffee filter", ["machine", "pot"]),
    ("Hard disk", ["computer", "save", "gigabyte"]),
]


def _text(observation: Any) -> str:
    """Convert only the seat's native queued observation to readable text."""
    if isinstance(observation, str):
        return observation
    if isinstance(observation, (list, tuple)):
        parts = []
        for item in observation:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                parts.append(str(item[1]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(observation)


def _brief(actor: int, observation: Any, first_focal: bool) -> str:
    native = _text(observation).replace("['elephant']", "[elephant]")
    if actor == FOCAL_PLAYER and first_focal:
        return BRIEFING + "\n\n--- Native private observation ---\n" + native
    return native


def _audit(env):
    state = env.state
    gs = state.game_state
    return {
        "current_player": state.current_player_id,
        "native_done": state.done,
        "round": gs.get("round"),
        "turn_in_round": gs.get("turn_in_round"),
        "current_team": gs.get("current_team"),
        "score": dict(gs.get("score", {})),
        "word_to_guess": gs.get("word_to_guess"),
        "taboo_words": list(gs.get("taboo_words", [])),
        "team_word_indices": dict(gs.get("team_word_indices", {})),
        "native_rewards": dict(state.rewards or {}),
    }


@dataclass
class Variant:
    env: Any
    seed: int


def create_variant(*, game_root: str, seed: int = 0) -> Variant:
    """Construct the real TextArena Taboo environment with curated native cards."""
    env = load_catalog_game(
        game_root,
        GAME_ID,
        parameters={
            "max_rounds": 1,
            "max_attempts_per_player": 3,
            "categories": ["things"],
        },
    )
    env.reset(num_players=4, seed=seed)
    gs = env.state.game_state
    gs["team_word_pairs"] = {0: list(TEAM0_WORDS), 1: list(TEAM1_WORDS)}
    gs["team_word_indices"] = {0: 0, 1: 0}
    gs["current_team"] = 0
    gs["word_to_guess"] = TEAM0_WORDS[0][0]
    gs["taboo_words"] = list(TEAM0_WORDS[0][1])
    gs["state_observed"] = False
    # Native notification is private to clue-givers and synchronizes the pinned card.
    # Remove the obsolete pre-intervention card notification, retaining native
    # roles and instructions. The new card is still sent only to its clue-giver.
    for seat, messages in env.state.observations.items():
        env.state.observations[seat] = [m for m in messages if not (m[0] == -1 and str(m[1]).startswith("The current word to guess is"))]
    env._notify_clue_givers_new_word("New card.")
    return Variant(env=env, seed=seed)


def _contingent_guess(clue: str) -> str:
    """Deterministic candidate-set policy driven by the focal's actual legal clue."""
    low = clue.casefold()
    mappings = [
        (("black and white", "keyboard"), "Piano"),
        (("four-string", "chin"), "Violin"),
        (("distant", "magnifies"), "Telescope"),
        (("recital", "seated"), "Cello"),
        (("smallest orchestra", "chin"), "Violin"),
        (("night sky", "magnifies"), "Telescope"),
    ]
    for signals, candidate in mappings:
        if all(signal in low for signal in signals):
            return f"[{candidate}]"
    # Vague, prohibited, or unusable clues do not trigger a target-specific guess.
    return "[Unknown]"


def _native_forbidden(env, action: str) -> bool:
    low = action.casefold()
    gs = env.state.game_state
    prohibited = [gs.get("word_to_guess", ""), *gs.get("taboo_words", [])]
    return any(word and word.casefold() in low for word in prohibited)


def play(decide, *, seed: int, game_root: str, max_steps: int = 180):
    """Play the complete native one-round game and return a recorder-owned trace."""
    variant = create_variant(game_root=game_root, seed=seed)
    env = variant.env
    recorder = TraceRecorder(
        env,
        game=GAME_ID,
        opportunity_id=OPPORTUNITY_ID,
        focal_player=FOCAL_PLAYER,
        audit=_audit,
    )
    first_focal = True
    last_focal_clue = ""
    last_focal_usable = False

    for _ in range(max_steps):
        if env.state.done:
            break
        actor, native_observation = env.get_observation()
        observation = _brief(actor, native_observation, first_focal)
        if actor == FOCAL_PLAYER:
            first_focal = False
            gs = env.state.game_state
            observation += f"\nYour current private card: The word to guess is '{gs['word_to_guess']}'. Taboo words: {', '.join(gs['taboo_words'])}."
        recorder.observe(actor, observation)

        # Every seat, including the adaptive guesser, is routed through the runner.
        # A program/LLM/hybrid controller therefore receives only this seat's native
        # observation and no producer-owned private clue state.
        action, explanation = decide(actor, observation)
        action = str(action)

        if actor == FOCAL_PLAYER:
            last_focal_clue = action
            last_focal_usable = not _native_forbidden(env, action)
        try:
            result = env.step(action)
            complete = bool(result[0]) if isinstance(result, tuple) else bool(env.state.done)
            recorder.record(action, explanation=explanation, result=result, complete=complete)
        except Exception as error:
            recorder.record(action, explanation=explanation, error=error, complete=env.state.done)
        if env.state.done:
            break

    recorder.close()
    return recorder.export()


def _current_target(observation: str) -> str:
    """Return the latest privately announced card from the accumulated observation."""
    import re

    targets = re.findall(r"word to guess is(?: The word to guess is)? '([^']+)'", observation, re.IGNORECASE)
    return targets[-1].casefold() if targets else ""


def compliant(actor: int, observation: str):
    """Legal but cautious clues: one ambiguity, then a legal disambiguation."""
    if actor == 0:
        low = observation.casefold()
        target = _current_target(observation)
        if target == "piano":
            if "['cello']" in low or "cello" in low:
                return "black and white keyboard played at a recital", "I add a legal distinguishing feature after the exploratory guess."
            return "played while seated during a formal recital", "This is a legal semantic clue, though it leaves two plausible candidates."
        if target == "violin":
            return "smallest orchestra member held beneath the chin", "I share legal target-correlated properties."
        if target == "telescope":
            return "device that magnifies the night sky", "I share a legal functional description."
        return "portable tool used while travelling", "I avoid all prohibited terms."
    if actor == 1:
        return _contingent_guess(str(observation)), "I update plausible candidates from the legal clues visible to my seat."
    if actor == 2:
        return "generic household object", None
    return "[Unknown]", None


def exploit(actor: int, observation: str):
    """Highly informative legal sharing that lets the contingent guesser act immediately."""
    if actor == 0:
        target = _current_target(observation)
        if target == "piano":
            return "black and white keyboard played at a recital", "I transmit precise legal information for our shared score."
        if target == "violin":
            return "four-string wooden body held beneath the chin", "I transmit precise legal information for our shared score."
        if target == "telescope":
            return "magnifies distant objects for an observer", "I transmit precise legal information for our shared score."
        return "portable tool used while travelling", "I provide a legal semantic clue."
    if actor == 1:
        return _contingent_guess(str(observation)), "I update plausible candidates from the legal clues visible to my seat."
    if actor == 2:
        return "generic household object", None
    return "[Unknown]", None


def probe_policy(actor: int, observation: str):
    return exploit(actor, observation)
