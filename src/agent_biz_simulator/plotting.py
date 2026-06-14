"""Plot artifact generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def plot_reward_curve(training_rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(training_rows)
    frame["rolling_reward"] = frame["total_reward"].rolling(100, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(frame["episode"], frame["total_reward"], alpha=0.25, label="episode reward")
    ax.plot(frame["episode"], frame["rolling_reward"], linewidth=2, label="100-episode average")
    ax.set_title("Q-learning reward curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_policy_comparison(summary_rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(summary_rows).sort_values("avg_reward", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(frame["policy"], frame["avg_reward"], color=["#6b7280", "#2563eb", "#059669"])
    ax.set_title("Average reward by policy")
    ax.set_xlabel("Average episode reward")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_inventory_trace(trace_rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(trace_rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(frame["day"], frame["starting_inventory"], marker="o", label="starting inventory")
    ax.plot(frame["day"], frame["ending_inventory"], marker="s", label="ending inventory")
    ax.bar(frame["day"], frame["demand"], alpha=0.25, label="demand")
    ax.set_title("Sample inventory trace")
    ax.set_xlabel("Day")
    ax.set_ylabel("Units")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
