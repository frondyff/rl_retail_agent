from agent_biz_simulator.q_learning import train_q_learning


def test_q_learning_returns_non_empty_table() -> None:
    result = train_q_learning(episodes=25, seed=123)

    assert result.q_table
    assert len(result.training_curve) == 25


def test_q_learning_is_deterministic_for_fixed_seed() -> None:
    first = train_q_learning(episodes=25, seed=123)
    second = train_q_learning(episodes=25, seed=123)

    assert first.training_curve == second.training_curve
    assert first.q_table == second.q_table
