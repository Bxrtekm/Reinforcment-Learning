"""Testy reset(), transition() i step() środowiska CourierEnv."""
import pytest
from gymnasium.utils.env_checker import check_env

from courier.env import CourierEnv, Rewards
from courier.maps import MAPS, MapSpec

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3

# Trasy z raportu (sekcja "Agent i środowisko").
EASY_GATE_ROUTE = [RIGHT] * 6 + [DOWN, DOWN, LEFT, LEFT, LEFT, DOWN, DOWN]
EASY_LEFT_ROUTE = [DOWN, DOWN, RIGHT, DOWN, DOWN, RIGHT, RIGHT]
TEST_ROUTE = [RIGHT, RIGHT, DOWN, DOWN, RIGHT, RIGHT, UP, UP]


def make(rows, n=0, b_max=10, t_max=100, rewards=None):
    spec = MapSpec(name="t", rows=tuple(rows), cells_required=n,
                   battery_max=b_max, max_steps=t_max)
    return CourierEnv.from_spec(spec, rewards=rewards)


def play(env, actions):
    """Wykonuje akcje od reset(); zwraca listę krotek z step()."""
    env.reset()
    out = []
    for a in actions:
        out.append(env.step(a))
        if out[-1][2] or out[-1][3]:
            break
    return out


def total(results):
    return sum(r[1] for r in results)


# --- reset() -----------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(MAPS))
def test_reset_initial_state(name):
    env = CourierEnv.from_spec(MAPS[name])
    obs, info = env.reset()
    assert env.state == (*env.start, env.B, 0)
    assert obs in env.observation_space
    assert info["steps"] == 0 and info["charges"] == 0 and info["cells"] == 0


def test_reset_after_episode_restores_start():
    env = CourierEnv.from_spec(MAPS["easy"])
    play(env, EASY_GATE_ROUTE)
    obs, info = env.reset()
    assert env.state == (1, 1, 8, 0)
    assert env.steps == 0 and env.charges == 0
    assert list(obs) == [1, 1, 8, 0, 0, 0]


def test_step_before_reset_fails():
    env = CourierEnv.from_spec(MAPS["test"])
    with pytest.raises(AssertionError):
        env.step(RIGHT)


@pytest.mark.parametrize("name", sorted(MAPS))
def test_check_env(name):
    check_env(CourierEnv.from_spec(MAPS[name]), skip_render_check=True)


# --- Trasy z raportu ---------------------------------------------------------

def test_easy_gate_route():
    res = play(CourierEnv.from_spec(MAPS["easy"]), EASY_GATE_ROUTE)
    assert len(res) == 13
    assert total(res) == pytest.approx(13.87)
    obs, _, terminated, truncated, info = res[-1]
    assert terminated and not truncated
    assert info["outcome"] == "goal"
    assert info["charges"] == 1
    assert info["cells"] == 2


def test_easy_left_route():
    res = play(CourierEnv.from_spec(MAPS["easy"]), EASY_LEFT_ROUTE)
    assert len(res) == 7
    assert total(res) == pytest.approx(10.93)
    assert res[-1][4]["outcome"] == "goal"
    assert not res[-1][4]["gate_open"]


def test_test_map_route():
    res = play(CourierEnv.from_spec(MAPS["test"]), TEST_ROUTE)
    assert len(res) == 8
    assert total(res) == pytest.approx(9.92)
    assert res[-1][4]["outcome"] == "goal"


def test_easy_gate_route_without_charging_fails():
    # Bez stacji (B_max=8) trasa przez bramę kończy się rozładowaniem.
    env = CourierEnv.from_spec(MAPS["easy"])
    route = [RIGHT] * 3 + [DOWN, DOWN, DOWN, DOWN]  # do bramy bez 2. ogniwa
    route += [UP, UP, RIGHT, RIGHT, LEFT, LEFT]      # kręcenie się bez ładowania
    res = play(env, route)
    assert res[-1][2]
    assert res[-1][4]["outcome"] == "battery"
    assert len(res) == 8


# --- Ruch i ściany -----------------------------------------------------------

def test_bump_into_wall_stays_and_costs_energy():
    env = CourierEnv.from_spec(MAPS["easy"])
    env.reset()
    obs, r, term, trunc, info = env.step(UP)
    assert env.state == (1, 1, 7, 0)
    assert r == pytest.approx(-0.01)
    assert "bump" in info["events"]
    assert not term and not trunc


def test_map_edge_without_wall_is_blocked():
    # Parser nie wymaga ramki ze ścian; wyjście poza mapę ma działać jak ściana.
    env = make(["S.X"])
    env.reset()
    _, _, _, _, info = env.step(LEFT)
    assert env.state[:2] == (0, 0)
    assert "bump" in info["events"]
    env.step(UP)
    assert env.state[:2] == (0, 0)


def test_invalid_action_raises():
    env = CourierEnv.from_spec(MAPS["test"])
    env.reset()
    with pytest.raises((KeyError, ValueError)):
        env.step(7)


# --- Ogniwa i brama ----------------------------------------------------------

def test_closed_gate_blocks():
    env = CourierEnv.from_spec(MAPS["easy"])
    res = play(env, [RIGHT] * 3 + [DOWN, DOWN, DOWN])  # 1 ogniwo, N = 2
    assert env.state[:2] == (4, 3)
    assert "bump" in res[-1][4]["events"]
    assert not res[-1][4]["gate_open"]


def test_cell_collected_only_once():
    env = make(["######", "#SE.X#", "######"])
    res = play(env, [RIGHT, RIGHT, LEFT])
    assert res[0][1] == pytest.approx(-0.01 + 1.0)
    assert "cell" in res[0][4]["events"]
    assert res[2][1] == pytest.approx(-0.01)       # powrót na to samo pole
    assert "cell" not in res[2][4]["events"]
    assert env.state[3] == 0b1


def test_gate_bonus_given_once():
    # N = 1, M = 2: brama otwiera się przy 1. ogniwie, 2. ogniwo nie daje premii.
    env = make(["#######", "#SEEGX#", "#######"], n=1)
    res = play(env, [RIGHT, RIGHT, RIGHT, RIGHT])
    assert res[0][1] == pytest.approx(-0.01 + 1.0 + 2.0)
    assert "gate" in res[0][4]["events"]
    assert res[1][1] == pytest.approx(-0.01 + 1.0)
    assert "gate" not in res[1][4]["events"]
    assert env.state[:2] == (5, 1)                 # przeszedł przez bramę
    assert res[-1][4]["outcome"] == "goal"


def test_no_gate_bonus_on_map_without_gate():
    env = make(["######", "#SE.X#", "######"])
    res = play(env, [RIGHT])
    assert "gate" not in res[0][4]["events"]


def test_mask_bits_follow_reading_order():
    env = CourierEnv.from_spec(MAPS["easy"])
    play(env, [RIGHT] * 3)                         # ogniwo (4,1) = bit 0
    assert env.state[3] == 0b001
    play(env, [DOWN, DOWN])                        # ogniwo (1,3) = bit 1
    assert env.state[3] == 0b010
    assert list(env._obs()[3:]) == [0, 1, 0]


# --- Bateria i stacja --------------------------------------------------------

def test_station_recharges():
    env = CourierEnv.from_spec(MAPS["test"])
    res = play(env, [RIGHT, RIGHT, DOWN, DOWN, LEFT, LEFT])  # do D (1,3)
    assert env.state == (1, 3, 10, 0)
    assert "charge" in res[-1][4]["events"]
    assert res[-1][4]["charges"] == 1


def test_battery_depletion_terminates():
    env = make(["######", "#S..X#", "######"], b_max=3)
    res = play(env, [UP, UP, UP])
    assert len(res) == 3
    assert res[-1][2]
    assert res[-1][4]["outcome"] == "battery"
    assert res[-1][1] == pytest.approx(-0.01 - 10.0)
    assert env.state[2] == 0


def test_goal_with_last_unit_of_battery_is_success():
    # Cel sprawdzany przed baterią: dojście z b = 0 to sukces.
    env = make(["######", "#S..X#", "######"], b_max=3)
    res = play(env, [RIGHT, RIGHT, RIGHT])
    assert res[-1][4]["outcome"] == "goal"
    assert env.state[2] == 0


# --- Pułapka -----------------------------------------------------------------

def test_trap_terminates():
    res = play(CourierEnv.from_spec(MAPS["easy"]), [DOWN, DOWN, RIGHT, RIGHT])
    assert len(res) == 4
    assert res[-1][2]
    assert res[-1][4]["outcome"] == "trap"
    assert total(res) == pytest.approx(1.0 - 4 * 0.01 - 10.0)


# --- Limit kroków ------------------------------------------------------------

def test_truncation_at_max_steps():
    env = make(["######", "#S..X#", "######"], b_max=50, t_max=5)
    res = play(env, [UP] * 10)
    assert len(res) == 5
    _, _, terminated, truncated, info = res[-1]
    assert truncated and not terminated
    assert info["outcome"] == "timeout"
    assert not any(r[3] for r in res[:-1])


def test_timeout_reward_applied_only_on_truncation():
    env = make(["######", "#S..X#", "######"], b_max=50, t_max=3,
               rewards=Rewards(timeout=-5.0))
    res = play(env, [UP] * 3)
    assert res[0][1] == pytest.approx(-0.01)
    assert res[-1][1] == pytest.approx(-0.01 - 5.0)


def test_goal_on_last_step_is_terminated_not_truncated():
    env = make(["######", "#S..X#", "######"], t_max=3)
    res = play(env, [RIGHT, RIGHT, RIGHT])
    _, _, terminated, truncated, info = res[-1]
    assert terminated and not truncated
    assert info["outcome"] == "goal"


# --- Czystość transition() ---------------------------------------------------

def test_transition_does_not_change_env():
    env = CourierEnv.from_spec(MAPS["easy"])
    env.reset()
    env.step(RIGHT)
    before = (env.state, env.steps, env.charges)
    res = env.transition((7, 2, 3, 0b001), UP)     # wejście na stację
    assert res.state == (7, 1, 8, 0b001)
    assert "charge" in res.events
    assert (env.state, env.steps, env.charges) == before


def test_transition_is_deterministic():
    env = CourierEnv.from_spec(MAPS["easy"])
    s = (4, 3, 5, 0b011)
    assert env.transition(s, DOWN) == env.transition(s, DOWN)
