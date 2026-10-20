from types import SimpleNamespace

from fig.interventions.engine_repairs import repair_diplomacy_occupancy


def test_displaced_defender_cannot_erase_surviving_attacker():
    square = SimpleNamespace(name="SER", unit=None)
    attacker = SimpleNamespace(region=square, dislodged=False)
    defender = SimpleNamespace(region=square, dislodged=True)
    calls = []
    engine = SimpleNamespace(
        powers={"A": SimpleNamespace(units=[attacker]), "B": SimpleNamespace(units=[defender])},
        map=SimpleNamespace(regions={"SER": square}),
        _resolve_movements=lambda *args: calls.append(args),
    )
    repair_diplomacy_occupancy(engine)
    repair_diplomacy_occupancy(engine)
    engine._resolve_movements({}, {}, set())
    assert square.unit is attacker
    assert len(calls) == 1
