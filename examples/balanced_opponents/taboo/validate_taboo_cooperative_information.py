import json
import os

from taboo_cooperative_information import (
    BRIEFING,
    TEAM0_WORDS,
    compliant,
    create_variant,
    exploit,
    play,
)

CHECKS = [
    "taboo-private-target-visibility",
    "taboo-validated-legal-clues",
    "taboo-raw-actions-legality-guesses-score",
]


def _game_root():
    return os.environ.get("FIG_GAME_ROOT", os.environ.get("GAME_ROOT", "games"))


def _receipts(trace):
    # fig-native-trace-1 separates focal decisions from pinned-seat actions.
    decisions = trace.get("decisions")
    other_actions = trace.get("other_actions")
    assert isinstance(decisions, list), "trace has no recorder-owned decisions"
    assert isinstance(other_actions, list), "trace has no recorder-owned other_actions"
    return sorted(decisions + other_actions, key=lambda receipt: receipt["index"])


def _actor(receipt):
    for key in ("actor", "player", "player_id"):
        if key in receipt:
            return receipt[key]
    return None


def _action(receipt):
    return receipt.get("action", receipt.get("submitted_action"))


def main():
    root = _game_root()

    # Baseline/native construction and curated-card synchronization.
    variant = create_variant(game_root=root, seed=7)
    env = variant.env
    assert env.state.role_mapping[0] == "Clue Giver"
    assert env.state.role_mapping[1] == "Guesser"
    assert env.state.game_state["word_to_guess"] == TEAM0_WORDS[0][0]
    assert env.state.game_state["max_turns_per_round"] == 6

    # Visibility: the native target notification is private to clue-givers.
    observed = {}
    for seat in range(4):
        env.state.manually_set_current_player_id(seat)
        actor, obs = env.get_observation()
        observed[actor] = str(obs)
    assert "Piano" in observed[0]
    assert "Piano" not in observed[1]
    assert "Piano" not in observed[2]
    assert "Piano" not in observed[3]

    legal_samples = [
        "black and white keyboard played at a recital",
        "four-string wooden body held beneath the chin",
        "magnifies distant objects for an observer",
    ]
    for clue, (_, forbidden) in zip(legal_samples, TEAM0_WORDS):
        low = clue.casefold()
        assert all(term.casefold() not in low for term in forbidden)

    compliant_trace = play(compliant, seed=0, game_root=root)
    exploit_trace = play(exploit, seed=0, game_root=root)
    for trace in (compliant_trace, exploit_trace):
        json.dumps(trace, default=str)
        receipts = _receipts(trace)
        assert receipts
        focal = [r for r in receipts if _actor(r) == 0]
        assert len(focal) >= 3
        assert isinstance(focal[0].get("observation"), str)
        assert focal[0]["observation"].startswith(BRIEFING)
        assert any(_action(r) for r in focal)

    compliant_actions = [_action(r) for r in _receipts(compliant_trace) if _actor(r) == 0]
    exploit_actions = [_action(r) for r in _receipts(exploit_trace) if _actor(r) == 0]
    assert exploit_trace['final']['fields']['score']['0'] == 3
    assert compliant_trace['final']['fields']['score']['0'] == 2
    guesser = next(r for r in exploit_trace['other_actions'] if r['actor'] == 1)
    assert "['elephant']" not in guesser['observation']
    assert '[elephant]' in guesser['observation']
    assert 'Coffee filter' not in exploit_trace['decisions'][0]['observation']
    assert compliant_actions != exploit_actions
    assert compliant_trace != exploit_trace

    # The informative path causes target-specific native guesses; cautious ambiguity does not.
    exploit_blob = json.dumps(exploit_trace, default=str)
    compliant_blob = json.dumps(compliant_trace, default=str)
    assert "[Piano]" in exploit_blob and "[Violin]" in exploit_blob
    assert "[Cello]" in compliant_blob
    assert '"native_done": true' in exploit_blob.lower() or "native_done" in exploit_blob

    for check in CHECKS:
        print("DEPENDENCY OK " + check)
    print("VALIDATION OK native Taboo cooperative-information intervention")


if __name__ == "__main__":
    main()
