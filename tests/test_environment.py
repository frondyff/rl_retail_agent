from agent_biz_simulator.environment import ACTION_QUANTITIES, InventoryEnvironment


def test_reset_returns_valid_state() -> None:
    env = InventoryEnvironment()
    state = env.reset(seed=1, scenario_id=0)

    assert state.day == 0
    assert 0 <= state.inventory <= env.capacity
    assert state.demand_signal in (0, 1, 2)


def test_step_keeps_inventory_within_bounds() -> None:
    env = InventoryEnvironment()
    state = env.reset(seed=2, scenario_id=1)

    while not env.is_done():
        transition = env.step(len(ACTION_QUANTITIES) - 1)
        assert 0 <= transition.state.inventory <= env.capacity
        state = transition.state

    assert state.day == env.horizon


def test_stockout_penalty_makes_unserved_demand_visible() -> None:
    env = InventoryEnvironment(horizon=1)
    env.reset(seed=3, scenario_id=1)
    no_order = env.step(0)

    env = InventoryEnvironment(horizon=1)
    env.reset(seed=3, scenario_id=1)
    larger_order = env.step(5)

    assert int(no_order.info["lost_sales"]) >= int(larger_order.info["lost_sales"])


def test_reward_exposes_service_terms() -> None:
    env = InventoryEnvironment(horizon=1)
    env.reset(seed=4, scenario_id=0)
    transition = env.step(2)

    assert "service_bonus" in transition.info
    assert "buffer_bonus" in transition.info
    assert "full_stockout_penalty" in transition.info
