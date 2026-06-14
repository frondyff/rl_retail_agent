"""Write the business recommendation memo from evaluation artifacts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from agent_biz_simulator.environment import SCENARIOS
from agent_biz_simulator.evaluation import evaluate_policies
from agent_biz_simulator.policies import RandomPolicy, ReorderUpToPolicy
from agent_biz_simulator.q_learning import train_q_learning
from agent_biz_simulator.reporting import business_memo_markdown, write_text_artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    root = Path.cwd()
    comparison_path = root / "artifacts/eval/policy_comparison.csv"
    if comparison_path.exists():
        with comparison_path.open(encoding="utf-8") as handle:
            rows: list[dict[str, Any]] = list(csv.DictReader(handle))
    else:
        q_result = train_q_learning(episodes=500 if args.quick else 2500)
        rows, _ = evaluate_policies(
            policies=[RandomPolicy(), ReorderUpToPolicy(), q_result.greedy_policy()],
            scenario_ids=tuple(range(len(SCENARIOS))),
            episodes_per_scenario=8 if args.quick else 30,
        )
    write_text_artifact(
        root / "artifacts/business/deploy_shadow_reject_memo.md",
        business_memo_markdown(rows),
    )


if __name__ == "__main__":
    main()
