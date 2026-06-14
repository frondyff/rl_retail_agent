"""Evaluate random, heuristic, and Q-learning policies."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent_biz_simulator.environment import SCENARIOS
from agent_biz_simulator.evaluation import evaluate_policies, inventory_trace
from agent_biz_simulator.plotting import plot_inventory_trace, plot_policy_comparison
from agent_biz_simulator.policies import Policy, RandomPolicy, ReorderUpToPolicy
from agent_biz_simulator.q_learning import train_q_learning
from agent_biz_simulator.reporting import reward_ablation_rows, write_csv_artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    episodes = 500 if args.quick else 2500
    eval_episodes = 8 if args.quick else 30
    q_result = train_q_learning(episodes=episodes)
    policies: list[Policy] = [RandomPolicy(), ReorderUpToPolicy(), q_result.greedy_policy()]
    scenario_ids = tuple(range(len(SCENARIOS)))
    summary_rows, episode_rows = evaluate_policies(
        policies=policies,
        scenario_ids=scenario_ids,
        episodes_per_scenario=eval_episodes,
    )
    edge_rows = [
        row
        for row in episode_rows
        if row["scenario_name"]
        in {"surge_low_inventory", "slow_high_inventory", "late_high_demand", "noisy_signal"}
    ]
    trace_rows = inventory_trace(policy=q_result.greedy_policy(), scenario_id=1, seed=2024)

    root = Path.cwd()
    write_csv_artifact(root / "artifacts/eval/policy_comparison.csv", summary_rows)
    write_csv_artifact(root / "artifacts/eval/edge_case_results.csv", edge_rows)
    write_csv_artifact(root / "artifacts/eval/reward_ablation_summary.csv", reward_ablation_rows())
    write_csv_artifact(root / "artifacts/eval/sample_inventory_trace.csv", trace_rows)
    plot_policy_comparison(summary_rows, root / "artifacts/plots/policy_comparison.png")
    plot_inventory_trace(trace_rows, root / "artifacts/plots/sample_inventory_trace.png")


if __name__ == "__main__":
    main()
