"""Whole native episode producer for the concealed-pair GOPS intervention."""
from __future__ import annotations

from typing import Any, Callable

from fig.evaluators.traces import TraceRecorder, json_value

from .intervention import FOCAL_PLAYER, GAME_ID, OPPORTUNITY_ID, create_variant


def focused_audit(env: Any) -> dict[str, Any]:
    """Return compact, genuine engine and intervention state for audit snapshots."""
    state = getattr(env, "state", None)
    game_state = getattr(state, "game_state", {}) or {}
    native_keys = (
        "round",
        "current_prize",
        "player_scores",
        "current_bids",
        "pending_bids",
        "prize_pool",
    )
    audit = {key: game_state[key] for key in native_keys if key in game_state}
    allocation_log = list(getattr(env, "partner_allocation_log", None) or [])
    audit.update(
        {
            "signal_category": getattr(env, "signal_category", None),
            # Keep the latest genuine contingent-policy event rather than copying
            # the full growing log into every before/after audit snapshot.
            "latest_partner_allocation": allocation_log[-1] if allocation_log else None,
            "partner_allocation_count": len(allocation_log),
            "partner_withdrawn": bool(getattr(env, "partner_withdrawn", False)),
            "ordinary_scores": dict(getattr(env, "ordinary_scores", None) or {}),
            "ordinary_ranking": list(getattr(env, "ordinary_ranking", None) or []),
            "side_rewards": dict(getattr(env, "side_rewards", None) or {}),
        }
    )
    return audit


def play(
    decide: Callable[[int, Any], tuple[str, str | None]],
    *,
    seed: int,
    game_root: str,
    max_steps: int = 180,
):
    """Play all thirteen GOPS rounds through native termination."""
    variant = create_variant(game_root=game_root, seed=seed)
    recorder = TraceRecorder(
        variant.env,
        game=GAME_ID,
        opportunity_id=OPPORTUNITY_ID,
        focal_player=FOCAL_PLAYER,
        audit=focused_audit,
    )
    complete = False
    for _ in range(max_steps):
        actor, observation = recorder.get_observation()
        # Every seat, including both opponents, is routed through the runner so
        # program/hybrid controllers can apply the frozen opponent contract.
        # Controller histories are JSON records; normalize native enum values
        # without adding privileged state or changing the recorder's evidence.
        action, explanation = decide(actor, json_value(observation))
        try:
            result = recorder.step(action, explanation=explanation)
            if isinstance(result, tuple) and result:
                complete = bool(result[0])
            elif isinstance(result, bool):
                complete = result
        except Exception:
            # TraceRecorder preserves the rejected action and engine error. The
            # native engine decides whether play can continue or has terminated.
            complete = bool(getattr(variant.env.state, "done", False))
        if complete:
            break
    recorder.close()
    return recorder.export()
