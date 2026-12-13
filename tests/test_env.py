import dataclasses

import pytest

from courier.env import CourierEnv
from courier.maps import MAPS, MapSpec

# Parametry map z tabeli w raporcie: (N, B_max, T_max).
REPORT_PARAMS = {
    "test": (0, 10, 30),
    "easy": (2, 8, 60),
}


@pytest.mark.parametrize("name", sorted(MAPS))
def test_maps_rectangular(name):
    rows = MAPS[name].rows
    assert len({len(r) for r in rows}) == 1, name


@pytest.mark.parametrize("name", sorted(MAPS))
def test_map_key_matches_name(name):
    assert MAPS[name].name == name


@pytest.mark.parametrize("name", sorted(MAPS))
def test_map_rows_are_tuple(name):
    # Krotka, żeby zamrożonej specyfikacji nie dało się zmienić od środka.
    assert isinstance(MAPS[name].rows, tuple)


def test_map_spec_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        MAPS["easy"].battery_max = 100


def test_maps_match_report_table():
    assert set(MAPS) == set(REPORT_PARAMS)
    for name, (n, b_max, t_max) in REPORT_PARAMS.items():
        spec = MAPS[name]
        assert (spec.cells_required, spec.battery_max, spec.max_steps) == (
            n, b_max, t_max,
        ), name


# --- CourierEnv.from_spec ----------------------------------------------------

@pytest.mark.parametrize("name", sorted(MAPS))
def test_from_spec_uses_spec_params(name):
    spec = MAPS[name]
    env = CourierEnv.from_spec(spec)
    assert env.N == spec.cells_required
    assert env.B == spec.battery_max
    assert env.max_steps == spec.max_steps


def test_from_spec_custom_map():
    spec = MapSpec(
        name="mini",
        rows=("#####", "#S.X#", "#####"),
        cells_required=0,
        battery_max=5,
        max_steps=10,
    )
    env = CourierEnv.from_spec(spec)
    assert env.start == (1, 1)
    assert env.goal == (3, 1)
    assert env.B == 5


def test_from_spec_invalid_params_rejected():
    # Specyfikacja z bramą, ale N = 0, musi zostać odrzucona przez parser.
    spec = MapSpec(
        name="bad",
        rows=("######", "#SEGX#", "######"),
        cells_required=0,
        battery_max=5,
        max_steps=10,
    )
    with pytest.raises(ValueError):
        CourierEnv.from_spec(spec)
