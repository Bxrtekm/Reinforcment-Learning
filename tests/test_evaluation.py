"""Testy pętli epizodu, ewaluacji, podsumowania i zapisu CSV."""

import csv

import numpy as np
import pytest

from courier.agents.agent_random import RandomAgent
from courier.agents.base import Agent
from courier.env import CourierEnv
from courier.evaluation import OUTCOMES, evaluate, run_episode, save_csv, summarize
from courier.maps import MAPS

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3

# Lewa trasa na easy: S(1,1) -> E(1,3) -> (2,5) -> X(4,5); 7 kroków, zwrot 10.93.
EASY_LEFT_ROUTE = [DOWN, DOWN, RIGHT, DOWN, DOWN, RIGHT, RIGHT]


def make_env(name):
    return CourierEnv.from_spec(MAPS[name])


class ScriptedAgent(Agent):
    """Gra z góry zadaną sekwencję akcji; reset() wraca na początek."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.i = 0

    def reset(self):
        self.i = 0

    def act(self, obs, greedy=False):
        a = self.actions[self.i]
        self.i += 1
        return a


class SpyAgent(Agent):
    """Losowy agent, który zapisuje wszystkie wywołania act/update/reset."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.acts = []
        self.updates = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def act(self, obs, greedy=False):
        a = int(self.rng.integers(4))
        self.acts.append((np.array(obs).copy(), greedy, a))
        return a

    def update(self, obs, action, reward, next_obs, terminated, truncated):
        self.updates.append(
            (np.array(obs).copy(), action, reward, np.array(next_obs).copy(), terminated, truncated)
        )


# ---------- run_episode ----------

def test_run_episode_scripted_route_matches_hand_computation():
    row = run_episode(make_env("easy"), ScriptedAgent(EASY_LEFT_ROUTE))
    assert row["outcome"] == "goal"
    assert row["length"] == 7
    assert row["return"] == pytest.approx(10.93)
    assert row["cells"] == 1
    assert row["gate_open"] is False
    assert row["charges"] == 0
    assert row["battery"] == 8 - 7


def test_run_episode_returns_expected_keys_and_plain_types():
    row = run_episode(make_env("easy"), RandomAgent(seed=0))
    assert set(row) == {"return", "length", "outcome", "cells", "gate_open", "charges", "battery"}
    assert type(row["return"]) is float
    for key in ("length", "cells", "charges", "battery"):
        assert type(row[key]) is int, key
    assert type(row["gate_open"]) is bool
    assert row["outcome"] in OUTCOMES


def test_run_episode_eval_mode_is_greedy_and_does_not_update():
    agent = SpyAgent()
    run_episode(make_env("easy"), agent, train=False)
    assert agent.acts and all(greedy is True for _, greedy, _ in agent.acts)
    assert agent.updates == []


def test_run_episode_train_mode_explores_and_updates_every_step():
    agent = SpyAgent()
    row = run_episode(make_env("easy"), agent, train=True)
    assert all(greedy is False for _, greedy, _ in agent.acts)
    assert len(agent.updates) == len(agent.acts) == row["length"]


def test_run_episode_train_mode_passes_consistent_transitions():
    agent = SpyAgent(seed=3)
    row = run_episode(make_env("easy"), agent, train=True)
    for k, (obs, action, reward, next_obs, terminated, truncated) in enumerate(agent.updates):
        act_obs, _, act_action = agent.acts[k]
        # update dostaje tę samą obserwację i akcję, które widział act
        np.testing.assert_array_equal(obs, act_obs)
        assert action == act_action
        # next_obs z kroku k to obs w kroku k+1 (czyli obs = next_obs działa)
        if k + 1 < len(agent.updates):
            np.testing.assert_array_equal(next_obs, agent.updates[k + 1][0])
            assert not terminated and not truncated
    last = agent.updates[-1]
    assert last[4] or last[5]
    assert sum(u[2] for u in agent.updates) == pytest.approx(row["return"])


def test_run_episode_observation_changes_during_episode():
    # pierwszy ruch w dół z S(1,1) na easy jest legalny, więc obs musi się zmienić
    seen = []

    class Recorder(ScriptedAgent):
        def act(self, obs, greedy=False):
            seen.append(np.array(obs).copy())
            return super().act(obs, greedy)

    run_episode(make_env("easy"), Recorder(EASY_LEFT_ROUTE))
    assert not np.array_equal(seen[0], seen[1])
    assert tuple(seen[1][:3]) == (1, 2, 7)  # (x, y, b) po pierwszym kroku


def test_run_episode_resets_agent_and_env():
    env = make_env("easy")
    agent = ScriptedAgent(EASY_LEFT_ROUTE)
    first = run_episode(env, agent)
    second = run_episode(env, agent)  # bez resetu agenta i środowiska poleciałby IndexError
    assert first == second


def test_run_episode_timeout_on_test_map():
    # chodzenie w tę i z powrotem między S(1,1) a (2,1) nie dociera do celu
    env = make_env("test")
    agent = ScriptedAgent([RIGHT, LEFT] * 100)
    row = run_episode(env, agent)
    assert row["outcome"] in ("battery", "timeout")
    assert row["length"] <= MAPS["test"].max_steps


# ---------- evaluate ----------

@pytest.mark.parametrize("n", [1, 5, 20])
def test_evaluate_returns_n_episodes_numbered_from_zero(n):
    results = evaluate(make_env("easy"), RandomAgent(seed=0), n)
    assert len(results) == n
    assert [row["episode"] for row in results] == list(range(n))


def test_evaluate_zero_episodes_returns_empty_list():
    assert evaluate(make_env("easy"), RandomAgent(seed=0), 0) == []


def test_evaluate_is_reproducible_with_same_seed():
    a = evaluate(make_env("easy"), RandomAgent(seed=7), 50)
    b = evaluate(make_env("easy"), RandomAgent(seed=7), 50)
    assert a == b


def test_evaluate_differs_with_different_seed():
    a = evaluate(make_env("easy"), RandomAgent(seed=1), 50)
    b = evaluate(make_env("easy"), RandomAgent(seed=2), 50)
    assert a != b


def test_evaluate_scripted_agent_always_succeeds():
    results = evaluate(make_env("easy"), ScriptedAgent(EASY_LEFT_ROUTE), 10)
    assert all(row["outcome"] == "goal" for row in results)


# ---------- summarize ----------

def _row(outcome, ret, length=5, charges=0, cells=0):
    return {"return": ret, "length": length, "outcome": outcome,
            "cells": cells, "gate_open": False, "charges": charges, "battery": 0}


def test_summarize_hand_computed_values():
    rows = [
        _row("goal", 10.0, length=7, charges=1, cells=2),
        _row("trap", -10.0, length=3, charges=0, cells=0),
        _row("goal", 8.0, length=5, charges=2, cells=1),
        _row("battery", -12.0, length=9, charges=1, cells=1),
    ]
    s = summarize(rows)
    assert s["episodes"] == 4
    assert s["success_rate"] == pytest.approx(0.5)
    assert s["mean_return"] == pytest.approx(-1.0)
    assert s["std_return"] == pytest.approx(np.std([10.0, -10.0, 8.0, -12.0]))
    assert s["mean_length"] == pytest.approx(6.0)
    assert s["mean_charges"] == pytest.approx(1.0)
    assert s["mean_cells"] == pytest.approx(1.0)
    assert (s["n_goal"], s["n_trap"], s["n_battery"], s["n_timeout"]) == (2, 1, 1, 0)


def test_summarize_always_has_all_outcome_keys():
    s = summarize([_row("goal", 1.0)])
    for outcome in OUTCOMES:
        assert "n_" + outcome in s
    assert s["n_timeout"] == 0


def test_summarize_outcome_counts_add_up():
    results = evaluate(make_env("easy"), RandomAgent(seed=0), 200)
    s = summarize(results)
    assert sum(s["n_" + o] for o in OUTCOMES) == s["episodes"] == 200


def test_summarize_returns_plain_python_types():
    s = summarize(evaluate(make_env("easy"), RandomAgent(seed=0), 20))
    for key, value in s.items():
        assert type(value) in (int, float), key


def test_summarize_empty_raises():
    with pytest.raises(ValueError):
        summarize([])


# ---------- save_csv ----------

def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_save_csv_roundtrip(tmp_path):
    results = evaluate(make_env("easy"), RandomAgent(seed=0), 10)
    path = tmp_path / "episodes.csv"
    save_csv(results, path)
    rows = _read_csv(path)
    assert len(rows) == 10
    assert list(rows[0].keys()) == list(results[0].keys())
    for orig, read in zip(results, rows):
        assert float(read["return"]) == pytest.approx(orig["return"])
        assert int(read["length"]) == orig["length"]
        assert read["outcome"] == orig["outcome"]
        assert int(read["episode"]) == orig["episode"]


def test_save_csv_creates_missing_directories(tmp_path):
    path = tmp_path / "a" / "b" / "out.csv"
    save_csv([_row("goal", 1.0)], path)
    assert path.exists()


def test_save_csv_accepts_str_path(tmp_path):
    path = tmp_path / "out.csv"
    save_csv([_row("goal", 1.0)], str(path))
    assert len(_read_csv(path)) == 1


def test_save_csv_has_no_blank_lines(tmp_path):
    path = tmp_path / "out.csv"
    save_csv([_row("goal", 1.0), _row("trap", -10.0)], path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and all(lines)


def test_save_csv_overwrites_existing_file(tmp_path):
    path = tmp_path / "out.csv"
    save_csv([_row("goal", 1.0)] * 5, path)
    save_csv([_row("trap", -10.0)], path)
    rows = _read_csv(path)
    assert len(rows) == 1 and rows[0]["outcome"] == "trap"


def test_save_csv_summary_row(tmp_path):
    path = tmp_path / "summary.csv"
    s = summarize(evaluate(make_env("easy"), RandomAgent(seed=0), 20))
    save_csv([s], path)
    rows = _read_csv(path)
    assert len(rows) == 1
    assert int(rows[0]["episodes"]) == 20


def test_save_csv_empty_raises(tmp_path):
    with pytest.raises(ValueError):
        save_csv([], tmp_path / "out.csv")


# ---------- RandomAgent ----------

def test_random_agent_actions_in_range_and_int():
    agent = RandomAgent(seed=0)
    actions = [agent.act(None) for _ in range(500)]
    assert all(type(a) is int and 0 <= a < 4 for a in actions)
    assert set(actions) == {0, 1, 2, 3}


def test_random_agent_same_seed_same_actions():
    a, b = RandomAgent(seed=11), RandomAgent(seed=11)
    assert [a.act(None) for _ in range(100)] == [b.act(None) for _ in range(100)]


def test_random_agent_update_and_reset_are_noops():
    agent = RandomAgent(seed=0)
    agent.reset()
    assert agent.update(None, 0, 0.0, None, False, False) is None


def test_base_agent_act_not_implemented():
    with pytest.raises(NotImplementedError):
        Agent().act(None)
