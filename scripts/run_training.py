"""Train Q-learning and write training artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent_biz_simulator.plotting import plot_reward_curve
from agent_biz_simulator.q_learning import q_table_rows, train_q_learning
from agent_biz_simulator.reporting import write_csv_artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    episodes = 500 if args.quick else 2500
    result = train_q_learning(episodes=episodes)
    root = Path.cwd()
    write_csv_artifact(root / "artifacts/q_learning/training_curve.csv", result.training_curve)
    write_csv_artifact(root / "artifacts/q_learning/q_table.csv", q_table_rows(result.q_table))
    plot_reward_curve(result.training_curve, root / "artifacts/plots/reward_curve.png")


if __name__ == "__main__":
    main()
