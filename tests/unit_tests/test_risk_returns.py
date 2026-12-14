import math

import torch

from opengigaflow import risk as risk_learning
from opengigaflow.ocean.drive import binding

GAMMA = 0.9
GAE_LAMBDA = 0.8


def reference_gae(values, costs, terminals, gamma, gae_lambda):
    advantages = torch.zeros_like(values)
    for segment in range(values.shape[0]):
        running = 0.0
        for step in reversed(range(values.shape[1])):
            if step == values.shape[1] - 1:
                running = 0.0
                continue
            not_done = 1.0 - terminals[segment, step + 1]
            delta = costs[segment, step + 1] + gamma * values[segment, step + 1] * not_done - values[segment, step]
            running = delta + gamma * gae_lambda * not_done * running
            advantages[segment, step] = running
    return advantages


def test_component_returns_match_each_components_gae():
    torch.manual_seed(0)
    values = torch.rand(2, 6, 2)
    costs = (torch.rand(2, 6, 2) > 0.7).float()
    terminals = torch.zeros(2, 6, dtype=torch.bool)
    terminals[0, 3] = True
    masks = torch.ones(2, 6, dtype=torch.bool)
    discounts = torch.tensor([GAMMA, 0.5])
    advantages, returns = risk_learning.compute_risk_returns(values, costs, terminals, masks, discounts, GAE_LAMBDA)
    for component_idx in range(2):
        expected = risk_learning.compute_puff_advantage(
            values[:, :, component_idx].contiguous(),
            costs[:, :, component_idx].contiguous(),
            terminals.float(),
            float(discounts[component_idx]),
            GAE_LAMBDA,
        )
        torch.testing.assert_close(advantages[:, :, component_idx], expected)
    torch.testing.assert_close(returns, advantages + values)


def test_puff_advantage_convention_matches_the_reference():
    torch.manual_seed(1)
    values = torch.rand(1, 5)
    costs = torch.rand(1, 5)
    terminals = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
    kernel = risk_learning.compute_puff_advantage(values, costs, terminals, GAMMA, GAE_LAMBDA)
    torch.testing.assert_close(kernel, reference_gae(values, costs, terminals, GAMMA, GAE_LAMBDA))


def test_masked_rows_get_zero_targets_and_end_the_sequence():
    values = torch.full((1, 4, 2), 0.5)
    costs = torch.zeros(1, 4, 2)
    costs[0, 3] = 1.0
    terminals = torch.zeros(1, 4, dtype=torch.bool)
    masks = torch.tensor([[True, True, False, True]])
    advantages, returns = risk_learning.compute_risk_returns(
        values, costs, terminals, masks, torch.tensor([GAMMA, GAMMA]), GAE_LAMBDA
    )
    assert torch.all(returns[0, 2] == 0.0)
    assert torch.all(advantages[0, 2] == 0.0)
    # the masked row cuts the chain, so row 1 never sees row 3's cost
    torch.testing.assert_close(advantages[0, 1], torch.full((2,), -0.5))


def test_transient_costs_are_scaled_to_a_discounted_fraction():
    dt_seconds = 0.1
    horizons = torch.tensor(risk_learning.component_list(3.0, 1.0), dtype=torch.float64)
    discounts = risk_learning.component_discounts(dt_seconds, horizons)
    scales = risk_learning.component_cost_scales(discounts)
    assert math.isclose(discounts[binding.RISK_TRANSIENT_IDX].item(), math.exp(-0.1), rel_tol=1e-6)
    assert scales[binding.RISK_LATENT_IDX].item() == 1.0
    assert math.isclose(scales[binding.RISK_TRANSIENT_IDX].item(), 1.0 - math.exp(-0.1), rel_tol=1e-5)


def test_history_windows_cross_the_segment_start_and_reset_at_episode_ends():
    agent_count, prior_steps = 2, 2
    history = risk_learning.RiskHistory(agent_count, prior_steps, (1,), torch.float32, 3, "cpu")
    all_agents = slice(0, agent_count)
    for step_value in (1.0, 2.0, 3.0):
        observations = torch.full((agent_count, 1), step_value)
        episode_ended = torch.tensor([False, step_value == 2.0])
        history.push(all_agents, observations, torch.zeros(agent_count, 3), episode_ended)
    torch.testing.assert_close(history.observations[:, :, 0], torch.tensor([[2.0, 3.0], [2.0, 3.0]]))
    assert history.lengths.tolist() == [2, 1]

    horizon = 3
    rollout = torch.tensor([[[10.0], [11.0], [12.0]]])
    prefix = history.observations[:1]
    windows = risk_learning.gather_observation_windows(rollout, prefix, torch.tensor([0, 1, 2]), horizon)
    torch.testing.assert_close(
        windows[:, :, 0], torch.tensor([[2.0, 3.0, 10.0], [3.0, 10.0, 11.0], [10.0, 11.0, 12.0]])
    )
