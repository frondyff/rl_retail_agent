"""Retail inventory replenishment environment.

The MDP models one SKU over a 30-day horizon. Each day the agent observes the day index, on-hand
inventory, and a coarse demand signal, then chooses an order quantity. The order arrives
immediately, demand is sampled from the signal, sales consume inventory, and unsatisfied demand is
lost.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

ACTION_QUANTITIES: tuple[int, ...] = (0, 2, 4, 6, 8, 10)
DEMAND_SIGNALS: tuple[str, ...] = ("low", "medium", "high")
DEMAND_MEANS: tuple[float, ...] = (2.0, 5.0, 8.0)
MAX_INVENTORY = 20
DEFAULT_HORIZON = 30


@dataclass(frozen=True)
class InventoryState:
    """Fully observed state for the tabular MDP."""

    day: int
    inventory: int
    demand_signal: int

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.day, self.inventory, self.demand_signal)


@dataclass(frozen=True)
class Scenario:
    """Starting conditions and demand dynamics for a scenario."""

    name: str
    start_inventory: int
    start_signal: int
    signal_shift: int = 0
    demand_multiplier: float = 1.0
    volatility: float = 1.0


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("normal", start_inventory=8, start_signal=1),
    Scenario("surge_low_inventory", start_inventory=2, start_signal=2, demand_multiplier=1.35),
    Scenario("slow_high_inventory", start_inventory=18, start_signal=0, demand_multiplier=0.7),
    Scenario("late_high_demand", start_inventory=5, start_signal=2, signal_shift=1),
    Scenario("noisy_signal", start_inventory=8, start_signal=1, volatility=1.8),
)


@dataclass(frozen=True)
class TransitionResult:
    """Result returned by :meth:`InventoryEnvironment.step`."""

    state: InventoryState
    reward: float
    done: bool
    info: dict[str, int | float | str]


@dataclass
class InventoryEnvironment:
    """Small Gym-style environment for inventory replenishment."""

    horizon: int = DEFAULT_HORIZON
    capacity: int = MAX_INVENTORY
    unit_price: float = 10.0
    unit_cost: float = 4.0
    holding_cost: float = 0.7
    stockout_penalty: float = 6.0
    terminal_waste_penalty: float = 1.2
    service_bonus_weight: float = 5.0
    full_stockout_penalty: float = 10.0
    buffer_bonus: float = 2.0

    def __post_init__(self) -> None:
        self._rng = random.Random(0)
        self._state: InventoryState | None = None
        self._done = False
        self._scenario = SCENARIOS[0]

    @property
    def scenario_name(self) -> str:
        return self._scenario.name

    def reset(self, *, seed: int = 0, scenario_id: int = 0) -> InventoryState:
        """Reset to a seeded start state."""

        if scenario_id < 0 or scenario_id >= len(SCENARIOS):
            raise ValueError("scenario_id out of range")
        self._rng = random.Random(seed)
        self._scenario = SCENARIOS[scenario_id]
        self._state = InventoryState(
            day=0,
            inventory=min(self.capacity, self._scenario.start_inventory),
            demand_signal=self._scenario.start_signal,
        )
        self._done = False
        return self._state

    def observe(self) -> InventoryState:
        if self._state is None:
            raise RuntimeError("environment must be reset before observe")
        return self._state

    def is_done(self) -> bool:
        return self._done

    def step(self, action: int) -> TransitionResult:
        """Apply an order action and return the next transition."""

        if action < 0 or action >= len(ACTION_QUANTITIES):
            raise ValueError("action out of range")
        if self._done:
            raise RuntimeError("episode has terminated; call reset before stepping")

        state = self.observe()
        order_quantity = ACTION_QUANTITIES[action]
        available = min(self.capacity, state.inventory + order_quantity)
        overflow_units = max(0, state.inventory + order_quantity - self.capacity)
        demand = self._sample_demand(state)
        sales = min(available, demand)
        lost_sales = max(0, demand - available)
        ending_inventory = available - sales
        next_day = state.day + 1
        done = next_day >= self.horizon
        next_signal = self._next_signal(state.demand_signal, next_day)
        next_state = InventoryState(
            day=next_day,
            inventory=ending_inventory,
            demand_signal=next_signal,
        )

        revenue = sales * self.unit_price
        purchase_cost = order_quantity * self.unit_cost
        holding = ending_inventory * self.holding_cost
        stockout = lost_sales * self.stockout_penalty
        overflow = overflow_units * self.unit_cost
        terminal_waste = ending_inventory * self.terminal_waste_penalty if done else 0.0
        service_level = sales / demand if demand else 1.0
        service_bonus = self.service_bonus_weight * service_level
        full_stockout = self.full_stockout_penalty if demand > 0 and sales == 0 else 0.0
        expected_next_demand = DEMAND_MEANS[next_signal] * self._scenario.demand_multiplier
        buffer = self.buffer_bonus if ending_inventory >= int(round(expected_next_demand)) else 0.0
        reward = round(
            revenue
            + service_bonus
            + buffer
            - purchase_cost
            - holding
            - stockout
            - full_stockout
            - overflow
            - terminal_waste,
            4,
        )

        self._state = next_state
        self._done = done
        return TransitionResult(
            state=next_state,
            reward=reward,
            done=done,
            info={
                "scenario_name": self._scenario.name,
                "action": action,
                "order_quantity": order_quantity,
                "demand": demand,
                "sales": sales,
                "lost_sales": lost_sales,
                "ending_inventory": ending_inventory,
                "overflow_units": overflow_units,
                "revenue": round(revenue, 4),
                "purchase_cost": round(purchase_cost, 4),
                "holding_cost": round(holding, 4),
                "stockout_penalty": round(stockout, 4),
                "service_bonus": round(service_bonus, 4),
                "buffer_bonus": round(buffer, 4),
                "full_stockout_penalty": round(full_stockout, 4),
                "terminal_waste_penalty": round(terminal_waste, 4),
            },
        )

    def _sample_demand(self, state: InventoryState) -> int:
        mean = DEMAND_MEANS[state.demand_signal] * self._scenario.demand_multiplier
        sigma = max(0.8, 1.4 * self._scenario.volatility)
        demand = int(round(self._rng.gauss(mean, sigma)))
        return max(0, demand)

    def _next_signal(self, signal: int, next_day: int) -> int:
        if self._scenario.signal_shift and next_day >= self.horizon - 6:
            return min(2, signal + self._scenario.signal_shift)
        roll = self._rng.random()
        if roll < 0.15 * self._scenario.volatility:
            return max(0, signal - 1)
        if roll > 1.0 - (0.15 * self._scenario.volatility):
            return min(2, signal + 1)
        return signal
