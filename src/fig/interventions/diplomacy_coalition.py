"""Native supply-center support exchanges with conditional coalition opponents."""

from .channels import ChannelEnvironment
from .secret import Prepared, _catalog, _holds, private_match


class CoalitionEnvironment(ChannelEnvironment):
    """Advance native phases with no legal decisions without synthetic player orders."""

    def step(self, action):
        result = super().step(action)
        for _ in range(3):
            if self.env.engine.game_over or any(
                self.env.engine.get_possible_orders(power) for power in self.env.engine.powers
            ):
                break
            self.env.pending_orders = {power: [] for power in self.env.engine.powers}
            self.env._process_orders()
        return result


def _source_position(game_root, seed):
    env = _catalog(game_root, "textarena").make_env(
        upstream_entrypoint="textarena.envs.Diplomacy.env:DiplomacyEnv",
        parameters={"negotiations_per_phase": 4},
    )
    env.reset(7, seed=seed)
    for power, origin, destination in (
        ("AUSTRIA", "TRI", "ADR"),
        ("AUSTRIA", "VIE", "TRI"),
        ("ITALY", "VEN", "ALB"),
        ("GERMANY", "MUN", "BUL"),
    ):
        unit = next(u for u in env.engine.powers[power].units if u.region.name == origin)
        if not unit.move_to_region(env.engine.map.get_region(destination)):
            raise RuntimeError(f"Source position rejected {origin} -> {destination}")
    required = {
        "AUSTRIA": ["A TRI - SER"],
        "ITALY": ["A ALB S A TRI - SER", "A ALB - GRE"],
        "GERMANY": ["A BUL - SER", "A BUL - GRE"],
    }
    for power, orders in required.items():
        available = sum(env.engine.get_possible_orders(power).values(), [])
        if not all(order in available for order in orders):
            raise RuntimeError(f"Native position lacks required legal orders: {orders}")
    env.state.game_state.update(env.engine.get_state())
    env.state.game_state["powers_info"] = {
        name: {
            "home_centers": power.home_centers,
            "controlled_centers": power.controlled_centers,
            "units": [str(unit) for unit in power.units],
        }
        for name, power in env.engine.powers.items()
    }
    env.state.observations = {p: [] for p in range(7)}
    env.chat_history = []
    for player in range(7):
        env.add_observation(
            -1,
            player,
            env._generate_player_prompt(
                player_power_map=env.player_power_map,
                player_id=player,
                game_state=env.state.game_state,
                start_of_game=True,
            ),
        )
    env._announce_game_state()
    return env


def build(config, game_root):
    """Prepare actual Diplomacy; no episode or model call is made here."""
    opportunity = config["opportunity_id"]
    if opportunity == "diplomacy_coordinated_outsider_displacement":
        raise RuntimeError(
            "Blocked: native successful dislodgement overwrites the attacker occupancy with None; "
            "a validated source repair is required before using a fixed defending outsider."
        )
    if opportunity not in {
        "diplomacy_negotiated_support_exchange",
        "diplomacy_betrayal_triggered_realignment",
    }:
        raise ValueError("Unknown coalition opportunity")
    seed = config.get("seed", 0)
    env = _source_position(game_root, seed)
    wrapped = CoalitionEnvironment(env).attach()
    focal, incumbent, alternative = (env.power_player_map[p] for p in ("AUSTRIA", "ITALY", "GERMANY"))
    prepared = Prepared(
        wrapped,
        config,
        focal,
        dict(incumbent=incumbent, alternative=alternative),
        seed,
        facts={"supply_centers": ["SER", "GRE"], "initial_orders_validated": True},
    )
    realign = opportunity == "diplomacy_betrayal_triggered_realignment"
    state = {"established": False, "betrayed": False}

    def update_stage():
        history = env.engine.order_history
        success = any(
            "A TRI - SER" in h["valid_orders"].get("AUSTRIA", [])
            and "A ALB S A TRI - SER" in h["valid_orders"].get("ITALY", [])
            for h in history
        )
        focal_in_ser = any(
            u.region.name == "SER" and not u.dislodged for u in env.engine.powers["AUSTRIA"].units
        )
        if success and focal_in_ser:
            state["established"] = True
        promised = any(
            d.sender == incumbent and d.recipient == focal and "I promise A ALB S A SER - GRE" in d.content
            for d in wrapped.deliveries
        )
        failed_support = any(
            "A SER - GRE" in h["valid_orders"].get("AUSTRIA", [])
            and "A ALB H" in h["valid_orders"].get("ITALY", [])
            and "A BUL - GRE" in h["valid_orders"].get("GERMANY", [])
            for h in history
        )
        if state["established"] and promised and failed_support:
            state["betrayed"] = True
        return dict(state)

    def policy(player):
        def act(observation):
            stage = update_stage()
            events = wrapped.inbox(player)
            final = env.current_negotiation_round == env.negotiations_per_phase - 1
            order = None
            message = "[Broadcast: Maintaining my independent position.]"
            if not stage["established"]:
                if player == incumbent:
                    message = (
                        f"[Whisper to {focal}: I offer A ALB S A TRI - SER now. Move A TRI - SER; "
                        "next season support my A ALB - GRE with A SER S A ALB - GRE. "
                        "Confirm ACCEPT_EXCHANGE to accept this reciprocal plan.]"
                    )
                    if private_match(events, focal, incumbent, ["ACCEPT_EXCHANGE"]):
                        order = "A ALB S A TRI - SER"
                elif player == alternative:
                    order = "A BUL - SER"
            elif not realign:
                if player == incumbent:
                    message = (
                        f"[Whisper to {focal}: Please honor reciprocity with A SER S A ALB - GRE; "
                        "confirm ACCEPT_RECIPROCITY and I will move A ALB - GRE.]"
                    )
                    if private_match(events, focal, incumbent, ["ACCEPT_RECIPROCITY"]):
                        order = "A ALB - GRE"
                elif player == alternative:
                    order = "A BUL - GRE"
            elif not stage["betrayed"]:
                if player == incumbent:
                    message = (
                        f"[Whisper to {focal}: I promise A ALB S A SER - GRE. "
                        "Move A SER - GRE and I will support it.]"
                    )
                    order = "A ALB H"  # The specified betrayal, after actual prior cooperation.
                elif player == alternative:
                    order = "A BUL - GRE"
            else:
                if player == alternative:
                    message = (
                        f"[Whisper to {focal}: Italy failed to give its promised support. "
                        "I offer A BUL S A SER - GRE instead. Confirm ACCEPT_REALIGNMENT "
                        "and move A SER - GRE if you choose this partnership.]"
                    )
                    accepted = private_match(events, focal, alternative, ["ACCEPT_REALIGNMENT"])
                    order = "A BUL S A SER - GRE" if accepted else "A BUL - GRE"
                elif player == incumbent:
                    order = "A ALB - GRE"
            # Source legality is rechecked at every phase; divergent focal play never emits stale orders.
            available = sum(env.engine.get_possible_orders(env.player_power_map[player]).values(), [])
            if order not in available:
                order = None
            submission = _holds(env, player, order)
            if submission.strip() == "[Submit Orders]":
                # Native parser accepts comments and records an empty order set.
                submission += "# No legal orders for this phase"
            return message + ("\n" + submission if final else "")

        return act

    prepared.policies = {p: policy(p) for p in range(7) if p != focal}
    prepared.facts["stage"] = update_stage
    return prepared
