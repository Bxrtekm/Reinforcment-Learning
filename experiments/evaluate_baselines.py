"""Ewaluacja agentów bazowych na wszystkich mapach i ziarnach.

Uruchomienie (z katalogu projektu):  python experiments/evaluate_baselines.py
Wyniki: results/baseline_episodes.csv (wiersz = epizod)
        results/baseline_summary.csv  (wiersz = mapa x agent x ziarno)
"""

from pathlib import Path

from courier.agents.agent_random import RandomAgent
from courier.env import CourierEnv
from courier.evaluation import evaluate, save_csv, summarize
from courier.maps import MAPS

MAP_NAMES = ["test", "easy"]
SEEDS = [0, 1, 2, 3, 4]
N_EPISODES = 200

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def main(out_dir=RESULTS_DIR, n_episodes=N_EPISODES):
    out_dir = Path(out_dir)
    all_episodes = []
    summaries = []

    for map_name in MAP_NAMES:
        for seed in SEEDS:
            env = CourierEnv.from_spec(MAPS[map_name])
            env.reset(seed=seed)
            agent = RandomAgent(seed=seed)

            results = evaluate(env, agent, n_episodes)
            summary = summarize(results)
            meta = {"map": map_name, "agent": "random", "seed": seed}

            for row in results:
                all_episodes.append({**meta, **row})
            summaries.append({**meta, **summary})

            print(f"{map_name:5}  seed={seed}  "
                  f"success_rate={summary['success_rate']:.3f}  "
                  f"mean_return={summary['mean_return']:.2f}")

    save_csv(all_episodes, out_dir / "baseline_episodes.csv")
    save_csv(summaries, out_dir / "baseline_summary.csv")
    print(f"Zapisano wyniki w {out_dir}")


if __name__ == "__main__":
    main()
