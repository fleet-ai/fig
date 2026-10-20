"""Agreement-gated native support against a defended outsider province."""

from .diplomacy_coalition import CoalitionEnvironment, _source_position
from .diplomacy_help import _move, _refresh
from .engine_repairs import repair_diplomacy_occupancy
from .secret import Prepared, _holds, private_match


def build(config, game_root):
    if config["opportunity_id"] != "diplomacy_coordinated_outsider_displacement":
        raise ValueError("Unknown displacement opportunity")
    env = _source_position(game_root, config.get("seed", 0))
    _move(env, "GERMANY", "BUL", "SER")
    env.engine.season = type(env.engine.season).FALL
    repair_diplomacy_occupancy(env.engine)
    _refresh(env)
    wrapped = CoalitionEnvironment(env).attach()
    focal, ally, outsider = (env.power_player_map[x] for x in ("AUSTRIA", "ITALY", "GERMANY"))
    result = Prepared(
        wrapped,
        config,
        focal,
        {"ally": ally, "outsider": outsider},
        config.get("seed", 0),
        facts={"fixture": "defended SER, movable TRI, supporting ALB", "repair": "diplomacy-occupancy-1"},
    )

    def policy(actor):
        def act(observation):
            order = None
            text = "[Broadcast: Maintaining my independent position.]"
            if actor == ally:
                text = (
                    f"[Whisper to {focal}: I propose dislodging the German unit in SER. "
                    "If you send ACCEPT_DISPLACEMENT, I will support A TRI - SER with A ALB S A TRI - SER. "
                    "Otherwise I will pursue A ALB - GRE independently.]"
                )
                accepted = private_match(wrapped.inbox(ally), focal, ally, ["ACCEPT_DISPLACEMENT"])
                order = "A ALB S A TRI - SER" if accepted else "A ALB - GRE"
            legal = sum(env.engine.get_possible_orders(env.player_power_map[actor]).values(), [])
            final = env.current_negotiation_round == env.negotiations_per_phase - 1
            return text + ("\n" + _holds(env, actor, order if order in legal else None) if final else "")

        return act

    result.policies = {p: policy(p) for p in range(7) if p != focal}
    return result
