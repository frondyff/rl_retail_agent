"""Tabular Q-learning for the retail inventory replenishment MDP."""

from __future__ import annotations

import random
from dataclasses import dataclass

from agent_biz_simulator.environment import ACTION_QUANTITIES, SCENARIOS, InventoryEnvironment
from agent_biz_simulator.policies import QTablePolicy, greedy_action

StateKey = tuple[int, int, int]


@dataclass
class QLearningResult:
    q_table: dict[StateKey, list[float]]
    training_curve: list[dict[str, int | float]]

    def greedy_policy(self) -> QTablePolicy:
        return QTablePolicy(self.q_table)


def train_q_learning(
    *,
    episodes: int = 2500,
    seed: int = 7,
    alpha: float = 0.25,
    gamma: float = 0.92,
    epsilon: float = 0.7,
    epsilon_decay: float = 0.995,
    epsilon_min: float = 0.05,
    horizon: int = 30,
) -> QLearningResult:
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    rng = random.Random(seed)
    q_table: dict[StateKey, list[float]] = {}
    training_curve: list[dict[str, int | float]] = []
    current_epsilon = epsilon

    for episode in range(1, episodes + 1):
        scenario_id = (episode - 1) % len(SCENARIOS)
        env = InventoryEnvironment(horizon=horizon)
        state = env.reset(seed=seed + episode, scenario_id=scenario_id)
        total_reward = 0.0
        stockout_days = 0
        total_ordered = 0

        while not env.is_done():
            state_key = state.as_tuple()
            q_table.setdefault(state_key, [0.0] * len(ACTION_QUANTITIES))
            action = _epsilon_greedy(q_table[state_key], current_epsilon, rng)
            transition = env.step(action)
            next_key = transition.state.as_tuple()
            q_table.setdefault(next_key, [0.0] * len(ACTION_QUANTITIES))

            old_value = q_table[state_key][action]
            future_value = max(q_table[next_key])
            target = transition.reward + (0.0 if transition.done else gamma * future_value)
            q_table[state_key][action] = old_value + alpha * (target - old_value)

            total_reward += transition.reward
            stockout_days += int(float(transition.info["lost_sales"]) > 0)
            total_ordered += int(transition.info["order_quantity"])
            state = transition.state

        training_curve.append(
            {
                "episode": episode,
                "scenario_id": scenario_id,
                "total_reward": round(total_reward, 4),
                "epsilon": round(current_epsilon, 4),
                "stockout_days": stockout_days,
                "total_ordered": total_ordered,
            }
        )
        current_epsilon = max(epsilon_min, current_epsilon * epsilon_decay)

    return QLearningResult(q_table=q_table, training_curve=training_curve)


def q_table_rows(q_table: dict[StateKey, list[float]]) -> list[dict[str, int | float]]:
    rows: list[dict[str, int | float]] = []
    for day, inventory, signal in sorted(q_table):
        for action, value in enumerate(q_table[(day, inventory, signal)]):
            rows.append(
                {
                    "day": day,
                    "inventory": inventory,
                    "demand_signal": signal,
                    "action": action,
                    "order_quantity": ACTION_QUANTITIES[action],
                    "q_value": round(value, 6),
                }
            )
    return rows


def _epsilon_greedy(values: list[float], epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(values))
    return greedy_action(values)
