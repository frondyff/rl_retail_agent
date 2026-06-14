# MDP Specification: Retail Inventory Replenishment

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
