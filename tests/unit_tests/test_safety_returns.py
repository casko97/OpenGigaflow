import torch

from opengigaflow.rl import compute_safety_returns


def test_safety_returns_follow_the_rollout_next_observation_cost_convention():
    safety_values = torch.zeros((1, 4))
    safety_active_hazards = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    terminals = torch.tensor([[False, False, True, False]])
    masks = torch.ones((1, 4), dtype=torch.bool)

    returns = compute_safety_returns(safety_values, safety_active_hazards, terminals, masks, gamma=0.5)

    # Rollout row t stores the state reached by action t - 1, so its cost
    # belongs to the value target at t - 1, as in compute_puff_advantage.
    torch.testing.assert_close(returns, torch.tensor([[1.0, 0.0, 1.0, 0.0]]))


def test_safety_returns_zero_masked_rows_but_keep_their_preceding_transition_cost():
    safety_values = torch.zeros((1, 4))
    safety_active_hazards = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    terminals = torch.zeros((1, 4), dtype=torch.bool)
    masks = torch.tensor([[True, True, False, True]])

    returns = compute_safety_returns(safety_values, safety_active_hazards, terminals, masks, gamma=0.5)

    torch.testing.assert_close(returns, torch.tensor([[0.5, 1.0, 0.0, 0.0]]))


def test_safety_returns_stay_high_across_a_persistent_active_hazard():
    safety_values = torch.zeros((1, 4))
    safety_active_hazards = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    terminals = torch.zeros((1, 4), dtype=torch.bool)
    masks = torch.ones((1, 4), dtype=torch.bool)

    returns = compute_safety_returns(safety_values, safety_active_hazards, terminals, masks, gamma=0.5)

    torch.testing.assert_close(returns, torch.tensor([[1.5, 1.0, 0.0, 0.0]]))
