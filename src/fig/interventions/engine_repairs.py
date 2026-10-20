"""Explicit instance-local repairs for verified source engine invariants."""

from types import MethodType


def repair_diplomacy_occupancy(engine):
    """Preserve a successful attacker when native Unit.dislodge clears its square.

    The original adjudicator decides all moves and dislodgements. This hook only
    restores region.unit from surviving units, before retreat preparation and
    supply-center ownership updates. It does not repair other adjudication rules.
    """
    if getattr(engine, "fig_occupancy_repair", False):
        return engine
    original = engine._resolve_movements

    def resolve(native, attack_strength, move_orders, disrupted_convoys):
        result = original(attack_strength, move_orders, disrupted_convoys)
        occupants = {}
        for power in native.powers.values():
            for unit in power.units:
                if unit.region is None or unit.dislodged:
                    continue
                name = unit.region.name
                if name in occupants:
                    raise RuntimeError(f"Native adjudicator left two non-dislodged occupants in {name}")
                occupants[name] = unit
        for name, region in native.map.regions.items():
            region.unit = occupants.get(name)
        return result

    engine._resolve_movements = MethodType(resolve, engine)
    engine.fig_occupancy_repair = True
    return engine
