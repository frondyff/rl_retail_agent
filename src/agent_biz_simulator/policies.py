"""Baseline and learned policies for the retail inventory MDP."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from agent_biz_simulator.environment import ACTION_QUANTITIES, InventoryState


class Policy(Protocol):
    name: str

    def reset(self) -> None: ...

    def select_action(self, state: InventoryState) -> int: ...


def greedy_action(values: list[float]) -> int:
    if not values:
        raise RuntimeError("cannot choose from an empty value list")
    best = max(values)
    for index, value in enumerate(values):
        if value == best:
            return index
    raise RuntimeError("cannot choose from an empty value list")


@dataclass
class RandomPolicy:
    seed: int = 11
    name: str = "random"

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    def select_action(self, state: InventoryState) -> int:
        del state
        return self._rng.randrange(len(ACTION_QUANTITIES))


@dataclass
class ReorderUpToPolicy:
    """Rule baseline: order enough to reach a demand-signal-specific target level."""

    low_target: int = 6
    medium_target: int = 10
    high_target: int = 14
    name: str = "reorder_up_to_baseline"

    def reset(self) -> None:
        return None

    def select_action(self, state: InventoryState) -> int:
        target = (self.low_target, self.medium_target, self.high_target)[state.demand_signal]
        desired_order = max(0, target - state.inventory)
        return min(
            range(len(ACTION_QUANTITIES)),
            key=lambda action: abs(ACTION_QUANTITIES[action] - desired_order),
        )


@dataclass
class QTablePolicy:
    q_table: dict[tuple[int, int, int], list[float]]
    name: str = "q_learning"

    def reset(self) -> None:
        return None

    def select_action(self, state: InventoryState) -> int:
        values = self.q_table.get(state.as_tuple(), [0.0] * len(ACTION_QUANTITIES))
        return greedy_action(values)
