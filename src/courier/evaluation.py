import csv
from pathlib import Path
from collections import Counter
import numpy as np

def run_episode(env, agent, train=False) -> dict:
    obs, info = env.reset()
    agent.reset()
    total_return = 0.0

    while True:
        action = agent.act(obs, greedy= not train)
        next_obs, r, terminated, truncated, info = env.step(action)
        if train:
            agent.update(obs, action, r, next_obs, terminated, truncated)
        total_return += r
        obs = next_obs
        if terminated or truncated:
            return {
                "return": total_return,
                "length": info["steps"],
                "outcome": info["outcome"],
                "cells":     info["cells"],
                "gate_open": info["gate_open"],
                "charges":   info["charges"],
                "battery": (info["state"][2]),
            }


def evaluate(env, agent, n_episodes) -> list[dict]:
    results = []
    for i in range(0, n_episodes):
        row = run_episode(env, agent, train = False)
        row["episode"] = i
        results.append(row)
    return results

OUTCOMES = ("goal", "trap", "battery", "timeout")


def summarize(results) -> dict:
    if not results:
        raise ValueError("summarize: pusta lista wyników")
    n = len(results)
    returns = [row["return"] for row in results]
    counts = Counter(row["outcome"] for row in results)

    summary = {
        "episodes": n,
        "success_rate": counts["goal"] / n,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean([row["length"] for row in results])),
        "mean_charges": float(np.mean([row["charges"] for row in results])),
        "mean_cells": float(np.mean([row["cells"] for row in results])),
    }
    for outcome in OUTCOMES:
        summary["n_" + outcome] = counts[outcome]
    return summary


def save_csv(results, path):
    if not results:
        raise ValueError("save_csv: pusta lista wyników")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
