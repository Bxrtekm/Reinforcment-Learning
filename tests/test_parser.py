"""Testy parsera mapy w CourierEnv.__init__."""
import pytest

from courier.env import CourierEnv
from courier.maps import MAPS

# Minimalna poprawna mapa: start, wolne pole, cel.
MINI = [
    "#####",
    "#S.X#",
    "#####",
]


# --- Mapy z projektu ---------------------------------------------------------

@pytest.mark.parametrize("name", sorted(MAPS))
def test_project_maps_load(name):
    CourierEnv.from_spec(MAPS[name])


def test_easy_layout():
    env = CourierEnv.from_spec(MAPS["easy"])
    assert env.W == 9 and env.H == 7
    assert env.start == (1, 1)
    assert env.goal == (4, 5)
    assert env.gate == (4, 4)
    # Kolejność czytania: wiersz po wierszu (y), w wierszu od lewej (x).
    assert env.cells == [(4, 1), (1, 3), (7, 3)]
    assert env.cell_index == {(4, 1): 0, (1, 3): 1, (7, 3): 2}
    assert env.has_gate
    assert env.M == 3
    assert env.N == 2


def test_test_map_layout():
    env = CourierEnv.from_spec(MAPS["test"])
    assert env.W == 7 and env.H == 5
    assert env.start == (1, 1)
    assert env.goal == (5, 1)
    assert env.cells == []
    assert not env.has_gate
    assert env.gate is None
    assert env.M == 0
    assert env.N == 0


def test_parser_does_not_modify_input():
    # Lista (nie krotka), żeby test faktycznie wykrył modyfikację w miejscu.
    rows = list(MAPS["easy"].rows)
    CourierEnv(rows, cells_required=2)
    assert rows == list(MAPS["easy"].rows)


# --- Przestrzenie akcji i obserwacji -----------------------------------------

def test_spaces_easy():
    env = CourierEnv.from_spec(MAPS["easy"])
    assert env.action_space.n == 4
    # (x, y, bateria 0..B_max, bit maski dla każdego ogniwa)
    assert list(env.observation_space.nvec) == [9, 7, 9, 2, 2, 2]


def test_spaces_without_cells():
    env = CourierEnv.from_spec(MAPS["test"])
    assert list(env.observation_space.nvec) == [7, 5, 11]


# --- Walidacja już zaimplementowana ------------------------------------------

def test_empty_map_rejected():
    with pytest.raises(ValueError):
        CourierEnv([])


def test_non_rectangular_rejected():
    with pytest.raises(ValueError, match="prostokątna"):
        CourierEnv(["#####", "#S.X", "#####"])


def test_unknown_char_rejected():
    with pytest.raises(ValueError, match="Nieznany znak"):
        CourierEnv(["#####", "#S?X#", "#####"])


@pytest.mark.parametrize("ch", list("#.EDT"))
def test_legend_chars_accepted(ch):
    # Znaki z legendy poza S, X i G (te mają osobne reguły liczności).
    rows = ["######", f"#S{ch}.X#", "######"]
    CourierEnv(rows, cells_required=0)


def test_gate_char_accepted():
    env = CourierEnv(["######", "#SEGX#", "######"], cells_required=1)
    assert env.has_gate


def test_missing_start_rejected():
    with pytest.raises(ValueError, match="startowego"):
        CourierEnv(["#####", "#..X#", "#####"])


def test_cells_required_above_m_rejected():
    rows = ["######", "#SEGX#", "######"]
    with pytest.raises(ValueError):
        CourierEnv(rows, cells_required=2)


def test_cells_required_negative_rejected():
    with pytest.raises(ValueError):
        CourierEnv(MINI, cells_required=-1)


# --- Liczność S, X, G i reguła bramy -----------------------------------------

def test_two_starts_rejected():
    with pytest.raises(ValueError):
        CourierEnv(["######", "#S.SX#", "######"])


def test_missing_goal_rejected():
    with pytest.raises(ValueError):
        CourierEnv(["#####", "#S..#", "#####"])


def test_two_goals_rejected():
    with pytest.raises(ValueError):
        CourierEnv(["######", "#SX.X#", "######"])


def test_two_gates_rejected():
    with pytest.raises(ValueError):
        CourierEnv(["#######", "#SEGGX#", "#######"], cells_required=1)


def test_gate_requires_at_least_one_cell():
    # Jest brama, więc musi być 1 <= N <= M.
    with pytest.raises(ValueError):
        CourierEnv(["######", "#SEGX#", "######"], cells_required=0)


def test_no_gate_means_n_zero_by_default():
    # Brak bramy oznacza N = 0, nawet gdy na mapie leżą ogniwa.
    env = CourierEnv(["######", "#SE.X#", "######"])
    assert env.N == 0


def test_no_gate_with_positive_n_rejected():
    with pytest.raises(ValueError):
        CourierEnv(["######", "#SE.X#", "######"], cells_required=1)
