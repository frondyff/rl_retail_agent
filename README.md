# Retail Inventory Sequential Decision Agent

I built this project to understand how reinforcement learning can support a practical business
decision: how much inventory a store should order each day. The simulator is intentionally small so
I can explain every part of the decision process instead of hiding the logic inside a large model.

The main question I test is simple: can a tabular Q-learning agent learn a better replenishment
policy than a basic rule-based ordering policy? The answer from the current experiment is useful
even though Q-learning does not win. The learned policy improves after reward redesign, but it still
stocks out too often compared with the heuristic baseline, so the responsible business decision is
to reject live deployment and use the result as a learning exercise.

## Quickstart

```bash
make sync
make smoke
make verify
```

Run the full local artifact pipeline:

```bash
make run
make check
```

## Problem Framing

The store manages one product for a 30-day horizon. Each day it observes inventory and a coarse
demand signal, then decides how many units to order.

| MDP part | Definition |
|---|---|
| State | `(day, inventory, demand_signal)` |
| Actions | order quantities `{0, 2, 4, 6, 8, 10}` |
| Transition | order arrives, stochastic demand occurs, inventory updates, demand signal can drift |
| Reward | revenue plus service/buffer bonuses, minus purchase, holding, stockout, overflow, and waste costs |
| Horizon | 30 days |
| Agent | epsilon-greedy tabular Q-learning |

```mermaid
flowchart LR
    S["State: day, inventory, demand signal"]
    A["Action: order quantity"]
    T["Transition: demand, sales, inventory update"]
    R["Reward: profit + service - costs"]
    S --> A --> T --> R --> S
```

The Q-learning update is:

```text
Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
```

## Reward Design

The first reward version under-penalized stockouts, so Q-learning learned to order too little. The
current reward explicitly adds customer-service terms:

| Reward term | Business meaning |
|---|---|
| `sales_revenue` | Earns money from satisfied demand |
| `purchase_cost` | Prevents unlimited ordering |
| `holding_cost` | Penalizes storage and tied-up cash |
| `stockout_penalty` | Penalizes lost sales and customer harm |
| `service_bonus` | Rewards satisfying demand directly |
| `buffer_bonus` | Encourages enough stock for likely next-day demand |
| `full_stockout_penalty` | Punishes empty-shelf days |
| `terminal_waste_penalty` | Discourages end-of-month overstock |

## Baselines And Agent

- `random`: orders a random allowed quantity. This is the floor.
- `reorder_up_to_baseline`: a simple rule that orders up to a target based on the demand signal.
- `q_learning`: learns action values from simulator rollouts and acts greedily from the Q-table.

The heuristic baseline is intentionally strong enough to matter. If Q-learning cannot beat it on
reward and stockout behavior, learning is not justified.

## Key Artifacts

After `make run` or `make smoke`, inspect:

- `artifacts/concepts/mdp_spec.md`
- `artifacts/q_learning/training_curve.csv`
- `artifacts/q_learning/q_table.csv`
- `artifacts/eval/policy_comparison.csv`
- `artifacts/eval/edge_case_results.csv`
- `artifacts/eval/sample_inventory_trace.csv`
- `artifacts/plots/reward_curve.png`
- `artifacts/plots/policy_comparison.png`
- `artifacts/plots/sample_inventory_trace.png`
- `artifacts/business/deploy_shadow_reject_memo.md`

## Evaluation

The evaluation compares policies over normal and edge-case scenarios:

- normal demand
- demand surge with low starting inventory
- low demand with high starting inventory
- late high-demand period
- noisy demand signal

Metrics include average reward, reward volatility, stockout rate, service level, ending inventory,
and average order quantity.

Reproducibility details:

```text
Training episodes: 2500
Evaluation episodes: 150 total
Scenarios: 5
Seeded runs: yes
Metrics: reward, stockout rate, service level, ending inventory, average order quantity
```

```mermaid
flowchart TD
    Train["Train Q-learning"]
    Eval["Evaluate policies"]
    Compare["Compare vs random and heuristic"]
    Risk["Check stockout, service level, edge cases"]
    Memo["Business decision: reject deployment"]
    Train --> Eval --> Compare --> Risk --> Memo
```

## Reward Redesign Result

| Metric | Old reward | New reward |
|---|---:|---:|
| Q-learning reward | 619.5053 | 733.4633 |
| Q-learning stockout rate | 0.3796 | 0.3316 |
| Q-learning service level | 0.8167 | 0.8470 |
| Q-learning ending inventory | 0.7867 | 1.5667 |

The new reward improved Q-learning behavior, but it still failed against the heuristic baseline.
That is the key evaluation result: the learned policy improved, but not enough for deployment.

The same result is saved as a small experiment artifact:

```text
artifacts/eval/reward_ablation_summary.csv
```

## Scientific Experiment Framing

```text
Hypothesis:
The original reward underpriced customer harm from stockouts, causing Q-learning to under-order.

Intervention:
Increase the stockout penalty and add service-level, buffer, and full-stockout reward terms.

Measured outcome:
Reward, stockout rate, service level, ending inventory, and average order quantity.

Result:
The new reward improved Q-learning reward, reduced stockouts, improved service level, and increased
ending inventory buffer.

Conclusion:
Reward design helped, but Q-learning still failed the deployment gates and did not beat the
heuristic baseline.
```

Policy behavior summary:

| Policy | Behavior |
|---|---|
| `random` | Orders without using state; useful only as a floor. |
| `reorder_up_to_baseline` | Maintains target inventory based on the demand signal. |
| `q_learning` | Learns a lower-ordering policy, improves after reward redesign, but still stocks out too often. |

Future experiment:

```text
Compare this Q-learning policy with value iteration or a richer state that includes previous demand
and previous stockout.
```

## Governance Gate

Reject live deployment if:

- Q-learning reward is below the heuristic baseline.
- Q-learning stockout rate is more than 3 percentage points above the baseline.
- Q-learning service level is below 95%.

The current Q-learning policy fails all three gates, so the business recommendation is reject live
deployment and use shadow logging only as a learning exercise.

## RL Interpretation

Q-learning is model-free and sample-based. It only improves through explored transitions. The
heuristic baseline already encodes domain knowledge, while Q-learning must discover replenishment
behavior from simulator experience. In this run, Q-learning learned a useful but understocking
policy.

## Failure Analysis

Reward can be hacked or mis-specified. The current reward explicitly adds service and buffer terms
because the first version under-penalized stockouts. If those terms are too strong, the agent may
over-order. A real deployment would also need supplier lead times, promotions, seasonality,
shelf-life, multi-SKU constraints, and inventory-record data quality checks.

The recommended production stance is in `artifacts/business/deploy_shadow_reject_memo.md`. The
current full run rejects live deployment because the learned policy does not beat the heuristic
baseline; shadow logging is only suggested as a learning exercise.

## Project Structure

```text
agent_biz_simulator/
├── README.md
├── Makefile
├── pyproject.toml
├── docs/
├── scripts/
├── src/agent_biz_simulator/
├── tests/
└── artifacts/
```
