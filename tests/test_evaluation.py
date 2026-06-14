from agent_biz_simulator.evaluation import evaluate_policies
from agent_biz_simulator.policies import RandomPolicy, ReorderUpToPolicy


def test_evaluation_outputs_expected_columns() -> None:
    summary, episodes = evaluate_policies(
        policies=[RandomPolicy(), ReorderUpToPolicy()],
        scenario_ids=[0],
        episodes_per_scenario=2,
    )

    assert summary
    assert episodes
    assert {
        "policy",
        "avg_reward",
        "reward_std",
        "avg_stockout_rate",
        "avg_service_level",
        "avg_ending_inventory",
        "avg_order_quantity",
        "episodes",
    }.issubset(summary[0])
    assert {"policy", "scenario_name", "total_reward", "actions"}.issubset(episodes[0])
