"""Policy evaluation for the retail inventory simulator."""

from __future__ import annotations

from collections.abc import Sequence

from agent_biz_simulator.environment import ACTION_QUANTITIES, SCENARIOS, InventoryEnvironment
from agent_biz_simulator.policies import Policy


def evaluate_policies(
    *,
    policies: Sequence[Policy],
    scenario_ids: Sequence[int],
    episodes_per_scenario: int = 25,
    base_seed: int = 1000,
    horizon: int = 30,
) -> tuple[list[dict[str, int | float | str]], list[dict[str, int | float | str]]]:
    episode_rows: list[dict[str, int | float | str]] = []
    for policy in policies:
        for scenario_id in scenario_ids:
            for episode_index in range(episodes_per_scenario):
                episode_rows.append(
                    simulate_episode(
                        policy=policy,
                        scenario_id=scenario_id,
                        seed=base_seed + episode_index,
                        horizon=horizon,
                    )[0]
                )
    return _summarize(episode_rows), episode_rows


def simulate_episode(
    *,
    policy: Policy,
    scenario_id: int,
    seed: int,
    horizon: int = 30,
) -> list[dict[str, int | float | str]]:
    policy.reset()
    env = InventoryEnvironment(horizon=horizon)
    state = env.reset(seed=seed, scenario_id=scenario_id)
    total_reward = 0.0
    total_demand = 0
    total_sales = 0
    total_lost_sales = 0
    total_ordered = 0
    stockout_days = 0
    trace: list[str] = []

    while not env.is_done():
        action = policy.select_action(state)
        transition = env.step(action)
        total_reward += transition.reward
        demand = int(transition.info["demand"])
        sales = int(transition.info["sales"])
        lost_sales = int(transition.info["lost_sales"])
        total_demand += demand
        total_sales += sales
        total_lost_sales += lost_sales
        stockout_days += int(lost_sales > 0)
        order_quantity = int(transition.info["order_quantity"])
        total_ordered += order_quantity
        trace.append(f"{state.day}:order_{order_quantity}:demand_{demand}:inv_{transition.state.inventory}")
        state = transition.state

    service_level = total_sales / total_demand if total_demand else 1.0
    return [
        {
            "policy": policy.name,
            "scenario_id": scenario_id,
            "scenario_name": SCENARIOS[scenario_id].name,
            "seed": seed,
            "total_reward": round(total_reward, 4),
            "stockout_rate": round(stockout_days / horizon, 4),
            "service_level": round(service_level, 4),
            "ending_inventory": state.inventory,
            "avg_order_quantity": round(total_ordered / horizon, 4),
            "total_lost_sales": total_lost_sales,
            "actions": " | ".join(trace),
        }
    ]


def inventory_trace(
    *,
    policy: Policy,
    scenario_id: int,
    seed: int,
    horizon: int = 30,
) -> list[dict[str, int | float | str]]:
    policy.reset()
    env = InventoryEnvironment(horizon=horizon)
    state = env.reset(seed=seed, scenario_id=scenario_id)
    rows: list[dict[str, int | float | str]] = []

    while not env.is_done():
        action = policy.select_action(state)
        transition = env.step(action)
        rows.append(
            {
                "day": state.day,
                "scenario_name": env.scenario_name,
                "policy": policy.name,
                "starting_inventory": state.inventory,
                "demand_signal": state.demand_signal,
                "order_quantity": ACTION_QUANTITIES[action],
                "demand": int(transition.info["demand"]),
                "sales": int(transition.info["sales"]),
                "lost_sales": int(transition.info["lost_sales"]),
                "ending_inventory": transition.state.inventory,
                "reward": transition.reward,
            }
        )
        state = transition.state
    return rows


def _summarize(
    episode_rows: Sequence[dict[str, int | float | str]],
) -> list[dict[str, int | float | str]]:
    policies = sorted({str(row["policy"]) for row in episode_rows})
    summary: list[dict[str, int | float | str]] = []
    for policy in policies:
        rows = [row for row in episode_rows if row["policy"] == policy]
        rewards = [float(row["total_reward"]) for row in rows]
        avg_reward = sum(rewards) / len(rewards)
        variance = sum((reward - avg_reward) ** 2 for reward in rewards) / len(rewards)
        summary.append(
            {
                "policy": policy,
                "avg_reward": round(avg_reward, 4),
                "reward_std": round(variance**0.5, 4),
                "avg_stockout_rate": round(
                    sum(float(row["stockout_rate"]) for row in rows) / len(rows), 4
                ),
                "avg_service_level": round(
                    sum(float(row["service_level"]) for row in rows) / len(rows), 4
                ),
                "avg_ending_inventory": round(
                    sum(float(row["ending_inventory"]) for row in rows) / len(rows), 4
                ),
                "avg_order_quantity": round(
                    sum(float(row["avg_order_quantity"]) for row in rows) / len(rows), 4
                ),
                "episodes": len(rows),
            }
        )
    return sorted(summary, key=lambda row: float(row["avg_reward"]), reverse=True)
