"""Test skryptu experiments/evaluate_baselines.py na małej liczbie epizodów."""

import csv
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "experiments" / "evaluate_baselines.py"


@pytest.fixture(scope="module")
def script():
    # run_name != "__main__", więc import nie uruchamia main() automatycznie
    return runpy.run_path(str(SCRIPT), run_name="baselines")


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_script_writes_both_csv_files(script, tmp_path):
    script["main"](out_dir=tmp_path, n_episodes=3)
    episodes = _read(tmp_path / "baseline_episodes.csv")
    summary = _read(tmp_path / "baseline_summary.csv")

    n_runs = len(script["MAP_NAMES"]) * len(script["SEEDS"])
    assert len(summary) == n_runs
    assert len(episodes) == n_runs * 3

    assert list(episodes[0])[:3] == ["map", "agent", "seed"]
    assert list(summary[0])[:3] == ["map", "agent", "seed"]
    assert {(r["map"], r["seed"]) for r in summary} == {
        (m, str(s)) for m in script["MAP_NAMES"] for s in script["SEEDS"]
    }
    assert all(int(r["episodes"]) == 3 for r in summary)


def test_script_is_reproducible(script, tmp_path):
    script["main"](out_dir=tmp_path / "a", n_episodes=5)
    script["main"](out_dir=tmp_path / "b", n_episodes=5)
    for name in ("baseline_episodes.csv", "baseline_summary.csv"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()


def test_script_different_seeds_give_different_results(script, tmp_path):
    # ziarno musi trafić do agenta jako seed=..., inaczej przebiegi byłyby
    # nieodtwarzalne albo agent losowałby tylko z części akcji
    script["main"](out_dir=tmp_path, n_episodes=50)
    summary = _read(tmp_path / "baseline_summary.csv")
    easy = [r for r in summary if r["map"] == "easy"]
    assert len({r["mean_return"] for r in easy}) > 1
