# Business Memo: Retail Inventory RL Policy

## Executive Summary

We tested a Q-learning replenishment policy against random and rule-based baselines. The reward
redesign improved Q-learning service level and reduced stockouts. However, the rule-based baseline
still achieved higher reward and much lower stockout risk. The learned policy should not control
inventory decisions. Recommendation: **REJECT live deployment**; use shadow logging only
as a learning exercise.

## Recommendation

**REJECT the Q-learning policy.** Do not deploy it directly.

The best simulator policy by average reward was `reorder_up_to_baseline` with average reward
`996.8173`. Q-learning scored `733.4633` versus the reorder-up-to baseline
at `996.8173`.

## Reward Redesign Result

| Metric | Old reward | New reward |
|---|---:|---:|
| Q-learning reward | 619.5053 | 733.4633 |
| Q-learning stockout rate | 0.3796 | 0.3316 |
| Q-learning service level | 0.8167 | 0.847 |
| Q-learning ending inventory | 0.7867 | 1.5667 |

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
