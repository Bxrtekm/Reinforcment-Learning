"""Testy render() środowiska CourierEnv."""
import warnings

import pytest
from gymnasium.utils.env_checker import check_env

from courier.env import CourierEnv
from courier.maps import MAPS

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


def ansi_env(name):
    env = CourierEnv.from_spec(MAPS[name], render_mode="ansi")
    env.reset()
    return env


def grid(text, env):
    """Część tekstu z samą mapą (H wierszy), bez linii stanu."""
    return text.splitlines()[: env.H]


# --- tryb ansi ----------------------------------------------------------------

def test_ansi_returns_map_with_agent_at_start():
    env = ansi_env("easy")
    text = env.render()
    assert isinstance(text, str)
    rows = grid(text, env)
    assert len(rows) == env.H and all(len(r) == env.W for r in rows)
    assert rows[1][1] == "@"
    assert sum(r.count("@") for r in rows) == 1


def test_agent_moves_and_start_is_cleared():
    env = ansi_env("easy")
    env.step(RIGHT)
    rows = grid(env.render(), env)
    assert rows[1][2] == "@"
    assert rows[1][1] == "."
    assert "S" not in "".join(rows)


def test_collected_cell_disappears():
    env = ansi_env("easy")
    for a in [RIGHT] * 4:                       # przez ogniwo (4,1) i dalej
        env.step(a)
    rows = grid(env.render(), env)
    assert rows[1][4] == "."
    assert rows[3][1] == "E" and rows[3][7] == "E"   # niezebrane zostają


def test_gate_shown_closed_then_open():
    env = ansi_env("easy")
    assert grid(env.render(), env)[4][4] == "G"
    for a in [RIGHT] * 6 + [DOWN, DOWN]:        # 2 ogniwa, N = 2
        env.step(a)
    assert grid(env.render(), env)[4][4] == "/"


def test_status_line_shows_step_and_battery():
    env = ansi_env("easy")
    for a in [RIGHT] * 3:
        env.step(a)
    status = env.render().splitlines()[env.H]
    assert "3/60" in status
    assert "5/8" in status


def test_render_does_not_modify_map():
    env = ansi_env("easy")
    before = [r[:] for r in env.rows]
    for a in [RIGHT] * 6 + [DOWN, DOWN]:
        env.step(a)
        env.render()
    assert env.rows == before


def test_render_after_reset_shows_fresh_map():
    env = ansi_env("easy")
    for a in [RIGHT] * 4:
        env.step(a)
    env.reset()
    rows = grid(env.render(), env)
    assert rows[1][1] == "@" and rows[1][4] == "E"


# --- tryb human ---------------------------------------------------------------

def test_human_prints_and_returns_none(capsys):
    env = CourierEnv.from_spec(MAPS["test"], render_mode="human")
    env.reset()
    capsys.readouterr()
    assert env.render() is None
    assert "@" in capsys.readouterr().out


def test_human_renders_on_reset_and_step(capsys):
    env = CourierEnv.from_spec(MAPS["test"], render_mode="human")
    env.reset()
    assert "@" in capsys.readouterr().out
    env.step(RIGHT)
    assert "@" in capsys.readouterr().out


def test_ansi_does_not_print(capsys):
    env = ansi_env("test")
    env.step(RIGHT)
    env.render()
    assert capsys.readouterr().out == ""


# --- zgodność z Gymnasium ---------------------------------------------------

def test_metadata_declares_render_fps():
    assert CourierEnv.metadata["render_fps"] > 0


@pytest.mark.parametrize("mode", ["ansi", "human"])
def test_check_env_render_without_render_warnings(mode, capsys):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(CourierEnv.from_spec(MAPS["easy"], render_mode=mode))
    render_warnings = [
        str(w.message) for w in caught
        if "render" in str(w.message).lower() and "spec" not in str(w.message)
    ]
    assert render_warnings == []
