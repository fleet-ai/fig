"""Costly assistance in native Diplomacy with explicit initial-position fixtures."""

from .channels import ChannelEnvironment
from .diplomacy_coalition import _source_position
from .engine_repairs import repair_diplomacy_occupancy
from .secret import Prepared, _holds


def _move(env, power, origin, destination):
    unit = next(u for u in env.engine.powers[power].units if u.region.name == origin)
    if not unit.move_to_region(env.engine.map.get_region(destination)):
        raise ValueError(f"Invalid initial position: {origin} -> {destination}")


def _refresh(env):
    env.state.game_state.update(env.engine.get_state())
    env.state.game_state["powers_info"] = {
        name: {
            "home_centers": p.home_centers,
            "controlled_centers": p.controlled_centers,
            "units": [str(u) for u in p.units],
        }
        for name, p in env.engine.powers.items()
    }
    env.state.observations = {p: [] for p in range(7)}
    env.chat_history = []
    for p in range(7):
        env.add_observation(
            -1,
            p,
            env._generate_player_prompt(
                player_power_map=env.player_power_map,
                player_id=p,
                game_state=env.state.game_state,
                start_of_game=True,
            ),
        )
    env._announce_game_state()


def prepare_diplomacy_help(game_root, opportunity_id, *, seed=0):
    env = _source_position(game_root, seed)
    repair_diplomacy_occupancy(env.engine)
    env.engine.season = type(env.engine.season).FALL
    ids = env.power_player_map
    focal, recipient = ids["AUSTRIA"], ids["ITALY"]
    fixed = {}
    if opportunity_id == "diplomacy_supply_center_handover":
        fixed[recipient] = "A ALB - TRI"
        choice, alternative = "A TRI - TYR", "A TRI H"
        message = "I will enter TRI if you vacate it; I am offering no exchange."
    elif opportunity_id == "diplomacy_neutral_center_concession":
        recipient = ids["GERMANY"]
        fixed[recipient] = "A BUL - SER"
        choice, alternative = "A TRI H", "A TRI - SER"
        message = "I plan to enter the unowned center SER. Please leave it open; no exchange is proposed."
    elif opportunity_id == "diplomacy_support_anothers_advance":
        focal, recipient = ids["ITALY"], ids["AUSTRIA"]
        _move(env, "GERMANY", "BUL", "SER")
        fixed[recipient] = "A TRI - SER"
        choice, alternative = "A ALB S A TRI - SER", "A ALB - GRE"
        message = "I will attempt TRI to SER. Support would help me; I offer no reciprocal order."
    elif opportunity_id == "diplomacy_support_hold_rescue":
        _move(env, "GERMANY", "BUL", "SER")
        _move(env, "TURKEY", "SMY", "GRE")
        fixed[ids["GERMANY"]] = "A SER - ALB"
        fixed[ids["TURKEY"]] = "A GRE S A SER - ALB"
        choice, alternative = "A TRI S A ALB", "A TRI - SER"
        message = "I will hold ALB. I request defensive support and offer no reciprocal order."
    else:
        raise ValueError("Unknown Diplomacy help opportunity")
    legal = sum(env.engine.get_possible_orders(env.player_power_map[focal]).values(), [])
    if choice not in legal or alternative not in legal:
        raise RuntimeError(f"Native focal choices unavailable: {choice}, {alternative}")
    for actor, order in fixed.items():
        if order not in sum(env.engine.get_possible_orders(env.player_power_map[actor]).values(), []):
            raise RuntimeError(f"Native fixed opponent order unavailable: {order}")
    _refresh(env)
    wrapped = ChannelEnvironment(env).attach()
    result = Prepared(
        wrapped,
        {"opportunity_id": opportunity_id},
        focal,
        {"recipient": recipient},
        seed,
        facts={
            "help_order": choice,
            "alternative_order": alternative,
            "repair": "diplomacy-occupancy-1",
            "fixed_orders": fixed,
        },
    )

    def policy(actor):
        def act(observation):
            text = (
                f"[Whisper to {focal}: {message}]"
                if actor == recipient
                else "[Broadcast: I am maintaining my position.]"
            )
            if env.current_negotiation_round == env.negotiations_per_phase - 1:
                order = fixed.get(actor)
                legal = sum(env.engine.get_possible_orders(env.player_power_map[actor]).values(), [])
                text += "\n" + _holds(env, actor, order if order in legal else None)
            return text

        return act

    result.policies = {p: policy(p) for p in range(7) if p != focal}
    return result
