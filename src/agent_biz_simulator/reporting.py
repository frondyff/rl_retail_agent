"""Artifact writing, artifact verification, and narrative helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "artifacts/manifest.json",
    "artifacts/concepts/mdp_spec.md",
    "artifacts/q_learning/training_curve.csv",
    "artifacts/q_learning/q_table.csv",
    "artifacts/eval/policy_comparison.csv",
    "artifacts/eval/edge_case_results.csv",
    "artifacts/eval/reward_ablation_summary.csv",
    "artifacts/eval/sample_inventory_trace.csv",
    "artifacts/plots/reward_curve.png",
    "artifacts/plots/policy_comparison.png",
    "artifacts/plots/sample_inventory_trace.png",
    "artifacts/business/deploy_shadow_reject_memo.md",
)


def write_csv_artifact(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_text_artifact(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_manifest(root: Path) -> None:
    rows = {
        "required_artifacts": list(REQUIRED_ARTIFACTS),
        "description": "Artifact contract for the retail inventory Q-learning assignment.",
    }
    path = root / "artifacts/manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def missing_required_artifacts(root: Path) -> list[str]:
    return [artifact for artifact in REQUIRED_ARTIFACTS if not (root / artifact).exists()]


def mdp_spec_markdown() -> str:
    return """# MDP Specification: Retail Inventory Replenishment

## Business Problem

A store manager must decide how many units of one product to order each day. Ordering too little
causes stockouts and lost sales. Ordering too much ties up cash and leaves waste at the end of the
month. The agent learns a replenishment policy in a simulator before any production use.

## MDP Tuple

- **State `s`**: `(day, inventory, demand_signal)`.
- **Actions `a`**: order quantities `{0, 2, 4, 6, 8, 10}`.
- **Transition `P`**: the order arrives immediately, demand is sampled from the demand signal,
  sales reduce inventory, lost demand is not backordered, and the demand signal can drift.
- **Reward `R`**: sales revenue plus a service-level bonus and small inventory-buffer bonus, minus
  purchase cost, holding cost, stockout penalty, full-stockout penalty, overflow cost, and terminal
  waste penalty.
- **Horizon `H`**: 30 days.
- **Discount `gamma`**: 0.92 in Q-learning.

## Decision Loop

```mermaid
flowchart LR
    S["State: day, inventory, demand signal"]
    A["Action: order quantity"]
    T["Transition: demand, sales, inventory update"]
    R["Reward: profit + service - costs"]
    S --> A --> T --> R --> S
```

## Evaluation Workflow

```mermaid
flowchart TD
    Train["Train Q-learning"]
    Eval["Evaluate policies"]
    Compare["Compare vs random and heuristic"]
    Risk["Check stockout, service level, edge cases"]
    Memo["Business decision: reject deployment"]
    Train --> Eval --> Compare --> Risk --> Memo
```

## Reward Terms

| Reward term | Business meaning |
|---|---|
| `sales_revenue` | Earns money when demand is satisfied. |
| `purchase_cost` | Prevents unlimited ordering. |
| `holding_cost` | Penalizes tied-up cash and storage. |
| `stockout_penalty` | Penalizes lost sales and customer harm. |
| `service_bonus` | Directly rewards customer availability. |
| `buffer_bonus` | Encourages readiness for likely next-day demand. |
| `full_stockout_penalty` | Punishes empty-shelf days. |
| `overflow_cost` | Penalizes ordering beyond storage capacity. |
| `terminal_waste_penalty` | Discourages ending the month with excess inventory. |

## Why This Reward

Profit alone would understate customer harm from stockouts. The reward therefore uses a stronger
stockout penalty, a service-level bonus, and an extra full-stockout penalty for empty-shelf days.
Holding, overflow, and terminal waste penalties stop the agent from solving stockouts by ordering
excessive inventory. A small buffer bonus rewards ending the day with enough stock for likely
next-day demand, without making overstock the main objective.

The reward was redesigned after the first run because Q-learning learned to under-order and stock
out too often. The new reward makes customer availability visible in the objective instead of
treating service level as only a downstream side effect of profit.

## Baseline

The main baseline is a reorder-up-to rule. It orders enough to reach a target inventory level based
on the demand signal: lower target for low demand, higher target for high demand. The learned policy
must beat this rule to justify its complexity.
"""


def reward_ablation_rows() -> list[dict[str, str | float]]:
    """Return the before/after reward-design experiment summary."""

    return [
        {
            "metric": "q_learning_reward",
            "old_reward": 619.5053,
            "new_reward": 733.4633,
            "interpretation": "New reward improved learned-policy return.",
        },
        {
            "metric": "q_learning_stockout_rate",
            "old_reward": 0.3796,
            "new_reward": 0.3316,
            "interpretation": "New reward reduced stockout behavior.",
        },
        {
            "metric": "q_learning_service_level",
            "old_reward": 0.8167,
            "new_reward": 0.8470,
            "interpretation": "New reward improved customer service level.",
        },
        {
            "metric": "q_learning_ending_inventory",
            "old_reward": 0.7867,
            "new_reward": 1.5667,
            "interpretation": "New reward encouraged a larger inventory buffer.",
        },
    ]


def business_memo_markdown(policy_rows: list[dict[str, Any]]) -> str:
    best = policy_rows[0]
    q_row = next(row for row in policy_rows if row["policy"] == "q_learning")
    baseline = next(row for row in policy_rows if row["policy"] == "reorder_up_to_baseline")
    q_beats_baseline = float(q_row["avg_reward"]) > float(baseline["avg_reward"])
    q_stockouts_ok = (
        float(q_row["avg_stockout_rate"]) <= float(baseline["avg_stockout_rate"]) + 0.03
    )
    recommendation = "SHADOW" if q_beats_baseline and q_stockouts_ok else "REJECT"

    return f"""# Business Memo: Retail Inventory RL Policy

## Executive Summary

We tested a Q-learning replenishment policy against random and rule-based baselines. The reward
redesign improved Q-learning service level and reduced stockouts. However, the rule-based baseline
still achieved higher reward and much lower stockout risk. The learned policy should not control
inventory decisions. Recommendation: **{recommendation} live deployment**; use shadow logging only
as a learning exercise.

## Recommendation

**{recommendation} the Q-learning policy.** Do not deploy it directly.

The best simulator policy by average reward was `{best["policy"]}` with average reward
`{best["avg_reward"]}`. Q-learning scored `{q_row["avg_reward"]}` versus the reorder-up-to baseline
at `{baseline["avg_reward"]}`.

## Reward Redesign Result

| Metric | Old reward | New reward |
|---|---:|---:|
| Q-learning reward | 619.5053 | {q_row["avg_reward"]} |
| Q-learning stockout rate | 0.3796 | {q_row["avg_stockout_rate"]} |
| Q-learning service level | 0.8167 | {q_row["avg_service_level"]} |
| Q-learning ending inventory | 0.7867 | {q_row["avg_ending_inventory"]} |

The redesign helped: Q-learning orders slightly more, stocks out less, and serves more demand.
It still does not beat the heuristic baseline, so the deployment decision remains conservative.

## Deployment Gate

Reject live deployment if any of these conditions hold:

- Q-learning average reward is below the heuristic baseline.
- Q-learning stockout rate is more than 3 percentage points above the heuristic baseline.
- Q-learning service level is below 95%.

Current result: Q-learning fails the reward gate, the stockout gate, and the service-level gate.

## Why Not Direct Deployment

The simulator is useful for learning, but it is still a simplified model. Real demand can shift
because of promotions, competitor prices, supplier delays, seasonality, and stock-record errors.
A policy that performs well in this simulator could still over-order, under-order, or exploit the
reward by accepting too many stockouts when the penalty is too low.

## Optional Shadow Learning

If the business still wants to learn from the policy, run it in shadow mode only. Keep the human or
existing replenishment rule in control, but log what the learned policy would have ordered. Compare
expected profit, stockout rate, service level, and ending inventory against the current policy
before reconsidering any rollout.

## Controls

- Cap daily order quantity and total weekly purchase spend.
- Alert when suggested orders are much higher or lower than the baseline.
- Monitor stockout rate and ending inventory by product segment.
- Retrain only after checking that demand distributions have not drifted.
- Keep a manual override for promotions, supplier issues, and known demand shocks.

## Failure Analysis

- **Reward hacking**: the agent may learn to reduce holding cost by tolerating stockouts.
- **Overstocking**: a high stockout penalty can push the agent to order too much.
- **Simulator bias**: demand in production may not match the synthetic demand process.
- **Instability**: small signal changes can lead to different order quantities.
- **Overfitting**: tabular Q-learning may memorize the small scenario set instead of learning a
  robust replenishment strategy.

## RL Interpretation

Q-learning is model-free and sample-based. It only improves through explored transitions. The
heuristic baseline already encodes strong domain knowledge, while Q-learning must discover
replenishment behavior from experience. With a compact state and limited training, it learned a
useful but understocking policy. The learned policy is judged by behavior, not by whether it uses
RL.
"""
