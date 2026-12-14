import math

import pytest
import torch

from opengigaflow.rl import compute_safety_returns, future_hazard_labels, safety_discount


def test_safety_discount_is_set_by_seconds_not_steps():
    assert safety_discount(0.3, 3.0) == pytest.approx(math.exp(-0.1))
    assert safety_discount(0.1, 3.0) ** 3 == pytest.approx(safety_discount(0.3, 3.0))


def test_safety_returns_follow_the_rollout_next_observation_cost_convention():
    safety_values = torch.zeros((1, 4))
    scaled_hazards = torch.tensor([[0.0, 0.5, 0.0, 0.5]])
    terminals = torch.tensor([[False, False, True, False]])
    masks = torch.ones((1, 4), dtype=torch.bool)

    returns = compute_safety_returns(safety_values, scaled_hazards, terminals, masks, gamma=0.5, gae_lambda=1.0)

    # row t stores the state reached by action t - 1, so its cost belongs to the target at t - 1
    torch.testing.assert_close(returns, torch.tensor([[0.5, 0.0, 0.5, 0.0]]))


def test_safety_returns_charge_a_collision_once_when_the_mask_drops():
    safety_values = torch.zeros((1, 4))
    scaled_hazards = torch.tensor([[0.0, 0.0, 0.5, 0.5]])
    terminals = torch.zeros((1, 4), dtype=torch.bool)
    masks = torch.tensor([[True, True, False, False]])

    returns = compute_safety_returns(safety_values, scaled_hazards, terminals, masks, gamma=0.5, gae_lambda=1.0)

    torch.testing.assert_close(returns, torch.tensor([[0.25, 0.5, 0.0, 0.0]]))


def test_safety_returns_stay_in_unit_interval_for_a_permanent_hazard():
    gamma = 0.9
    horizon = 64
    safety_values = torch.ones((1, horizon))
    scaled_hazards = torch.full((1, horizon), 1.0 - gamma)
    terminals = torch.zeros((1, horizon), dtype=torch.bool)
    masks = torch.ones((1, horizon), dtype=torch.bool)

    returns = compute_safety_returns(safety_values, scaled_hazards, terminals, masks, gamma, gae_lambda=0.95)

    torch.testing.assert_close(returns, torch.ones((1, horizon)))


def test_future_hazard_labels_look_ahead_without_crossing_episode_ends():
    active_hazards = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]])
    terminals = torch.tensor([[False, False, False, False, True, False, False, False]])
    masks = torch.ones((1, 8), dtype=torch.bool)

    labels = future_hazard_labels(active_hazards, terminals, masks, horizon_steps=2)

    assert labels.tolist() == [[False, True, True, False, True, True, False, False]]


def test_future_hazard_labels_count_the_hazard_on_the_masked_collision_row():
    active_hazards = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    terminals = torch.zeros((1, 4), dtype=torch.bool)
    masks = torch.tensor([[True, True, False, False]])

    labels = future_hazard_labels(active_hazards, terminals, masks, horizon_steps=1)

    assert labels.tolist() == [[False, True, False, False]]
