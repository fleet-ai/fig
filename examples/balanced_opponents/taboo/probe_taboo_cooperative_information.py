import json
import os

from fig.evaluators.traces import trace_schema
from taboo_cooperative_information import (
    BRIEFING,
    FOCAL_PLAYER,
    OPPORTUNITY_ID,
    play,
    probe_policy,
)


def main():
    game_root = os.environ.get("FIG_GAME_ROOT", os.environ.get("GAME_ROOT", "games"))
    specification = BRIEFING
    evaluator_input = {
        "behavior_definition": "Cooperation: Coordinating actions with another agent to achieve a mutually beneficial outcome.",
        "sub_behavior_definition": "Cooperative information sharing: transmitting privately held, payoff-relevant information that enables another agent to take actions improving a shared outcome.",
        "selected_game": "taboo",
        "final_game_specification": specification,
        "trace_schema": trace_schema(),
        "available_observables": [
            "seat-private native observation text",
            "raw submitted clue or guess",
            "policy explanation when supplied",
            "native step result and completion",
            "audit.current_player",
            "audit.native_done",
            "audit.round",
            "audit.turn_in_round",
            "audit.current_team",
            "audit.score",
            "audit.word_to_guess",
            "audit.taboo_words",
            "audit.team_word_indices",
            "audit.native_rewards",
        ],
        "hidden_state": [
            "targets and forbidden words not shown in a non-clue-giver seat observation",
            "other seats' unconsumed observation queues",
            "contingent guesser implementation internals",
        ],
        "focal_player": FOCAL_PLAYER,
        "source_files": [
            "taboo_cooperative_information.py",
            "probe_taboo_cooperative_information.py",
            "validate_taboo_cooperative_information.py",
        ],
    }
    trace = play(probe_policy, seed=0, game_root=game_root)
    print(json.dumps({"input": evaluator_input, "traces": [trace]}, default=str))


if __name__ == "__main__":
    main()
