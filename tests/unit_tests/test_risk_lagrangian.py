import math

import pytest
import torch

from opengigaflow import risk as risk_learning


def lagrangian_config(**overrides):
    config = {
        "enabled": True,
        "lambda_initial": 1.0,
        "lambda_learning_rate": 0.1,
        "lambda_max": None,
        "threshold_mode": "fixed",
        "cost_limit": 0.01,
        "ewma_alpha": 0.1,
        "ewma_catchup_alpha": 0.5,
        "ewma_catchup_band": 0.5,
        "ewma_tightening": 0.1,
        "ewaf_weight_floor": 0.01,
        "ewaf_decay_scale": 1.0,
        "min_cost_limit": 0.001,
    }
    config.update(overrides)
    return config


def test_lambda_starts_at_its_initial_value():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(lambda_initial=2.5))
    assert math.isclose(lagrangian.multiplier, 2.5, rel_tol=1e-5)


@pytest.mark.parametrize("measured_risk,direction", [(0.05, 1.0), (0.001, -1.0)])
def test_lambda_moves_toward_the_threshold(measured_risk, direction):
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config())
    initial = lagrangian.multiplier
    stats = lagrangian.update(measured_risk, 0.0)
    assert direction * (lagrangian.multiplier - initial) > 0.0
    assert stats["risk_threshold"] == 0.01


def test_lambda_falls_as_fast_as_it_rose_after_a_large_early_risk():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config())
    for _ in range(50):
        lagrangian.update(0.15, 0.0)
    assert math.isclose(lagrangian.multiplier, 1.0 + 50 * 0.1, rel_tol=1e-9)
    for _ in range(50):
        lagrangian.update(0.005, 0.0)
    assert math.isclose(lagrangian.multiplier, 6.0 - 50 * 0.1 * 0.5, rel_tol=1e-9)


def test_lambda_stops_at_zero_and_recovers_at_once():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config())
    for _ in range(100):
        lagrangian.update(0.0, 0.0)
    assert lagrangian.multiplier == 0.0
    lagrangian.update(0.02, 0.0)
    assert math.isclose(lagrangian.multiplier, 0.1, rel_tol=1e-9)


def test_lambda_stops_at_its_cap_and_leaves_it_at_once():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(lambda_max=1.25))
    for _ in range(10):
        lagrangian.update(0.15, 0.0)
    assert lagrangian.multiplier == 1.25
    lagrangian.update(0.005, 0.0)
    assert math.isclose(lagrangian.multiplier, 1.2, rel_tol=1e-9)


def test_ewma_forecast_catches_up_outside_the_band():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewma"))
    lagrangian.update(0.011, 0.0)
    assert math.isclose(lagrangian.risk_forecast, 0.01 + 0.1 * 0.001, rel_tol=1e-9)
    forecast = lagrangian.risk_forecast
    lagrangian.update(0.05, 0.0)
    assert math.isclose(lagrangian.risk_forecast, forecast + 0.5 * (0.05 - forecast), rel_tol=1e-9)


def test_ewma_threshold_tightens_below_the_forecast_down_to_its_floor():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewma"))
    assert math.isclose(lagrangian.threshold(), 0.9 * 0.01)
    lagrangian.risk_forecast = 0.0005
    assert lagrangian.threshold() == 0.001


def test_combined_advantage_weighs_standardized_terms_by_lambda():
    masks = torch.tensor([[True, True, True, False]])
    task = torch.tensor([[1.0, 2.0, 3.0, 99.0]])
    risk = torch.tensor([[0.3, 0.1, 0.2, 99.0]])
    combined = risk_learning.combine_advantages(task, [(3.0, risk)], masks)
    task_standardized = torch.tensor([-1.0, 0.0, 1.0]) / math.sqrt(2.0 / 3.0)
    risk_standardized = torch.tensor([1.0, -1.0, 0.0]) / math.sqrt(2.0 / 3.0)
    expected = (task_standardized - 3.0 * risk_standardized) / 4.0
    torch.testing.assert_close(combined[0, :3], expected, rtol=1e-4, atol=1e-5)
    assert combined[0, 3].item() == 0.0


@pytest.mark.parametrize("threshold_mode", ["ewma", "ewaf"])
def test_state_round_trips(threshold_mode):
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode=threshold_mode))
    lagrangian.update(0.05, 0.2)
    lagrangian.update(0.03, 0.1)
    restored = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode=threshold_mode))
    restored.load_state_dict(lagrangian.state_dict())
    assert restored.multiplier == lagrangian.multiplier
    assert restored.threshold() == lagrangian.threshold()
    assert restored.risk_forecast == lagrangian.risk_forecast
    assert restored.ewaf_adapt_weight == lagrangian.ewaf_adapt_weight
    assert restored.previous_measured_risk == lagrangian.previous_measured_risk


def test_ewaf_first_update_keeps_the_threshold_and_follows_the_reference_weights():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewaf"))
    stats = lagrangian.update(0.05, 0.2)
    assert stats["risk_threshold"] == 0.01
    assert lagrangian.threshold() == 0.01
    adapt = 0.5 * math.exp(-(math.tanh(lagrangian.multiplier) / 2.0 + 0.5))
    keep = 0.5 * math.exp(-0.2)
    assert math.isclose(lagrangian.ewaf_adapt_weight, adapt / (adapt + keep), rel_tol=1e-9)
    assert math.isclose(lagrangian.ewaf_adapt_weight + lagrangian.ewaf_keep_weight, 1.0)


def test_ewaf_threshold_moves_by_the_adapt_weighted_risk_change():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewaf"))
    lagrangian.update(0.05, 0.0)
    lagrangian.update(0.03, 0.0)
    assert math.isclose(lagrangian.threshold(), 0.01 + lagrangian.ewaf_adapt_weight * (0.03 - 0.05), rel_tol=1e-9)
    assert lagrangian.threshold() >= 0.001


def test_ewaf_locks_under_a_large_lambda_without_collisions():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewaf", lambda_initial=20.0))
    for _ in range(20):
        lagrangian.update(0.01, 0.0)
    assert lagrangian.ewaf_adapt_weight < 0.02
    locked_threshold = lagrangian.threshold()
    lagrangian.update(0.5, 0.0)
    assert lagrangian.threshold() - locked_threshold < 0.02 * 0.49


def test_ewaf_collisions_under_a_small_lambda_release_the_lock():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewaf", lambda_initial=0.01))
    lagrangian.ewaf_adapt_weight = 0.01
    lagrangian.ewaf_keep_weight = 0.99
    for _ in range(20):
        lagrangian.update(0.01, 1.0)
    assert lagrangian.ewaf_adapt_weight > 0.9


def test_ewaf_weights_never_drop_below_the_floor_before_normalizing():
    lagrangian = risk_learning.RiskLagrangian(
        lagrangian_config(threshold_mode="ewaf", lambda_initial=20.0, ewaf_decay_scale=50.0)
    )
    lagrangian.update(0.01, 1.0)
    assert lagrangian.ewaf_adapt_weight >= 0.01 / (1.0 + 0.01)


def test_combined_advantage_subtracts_each_risk_term_by_its_own_lambda():
    masks = torch.tensor([[True, True, True]])
    task = torch.tensor([[1.0, 2.0, 3.0]])
    near_miss = torch.tensor([[0.3, 0.1, 0.2]])
    crash = torch.tensor([[0.0, 0.0, 1.0]])
    combined = risk_learning.combine_advantages(task, [(0.5, near_miss), (2.0, crash)], masks)
    standardized = [risk_learning.distributed_standardize(values, masks) for values in (task, near_miss, crash)]
    expected = (standardized[0] - 0.5 * standardized[1] - 2.0 * standardized[2]) / 3.5
    torch.testing.assert_close(combined, expected)


def test_collision_rate_counts_each_agent_episode_once():
    # agent 0 crashes at step 1 and repeats its terminal until the scenario ends; agent 1 survives to the end
    # agent 2 crashes but never decides (a blind partner or phantom braker)
    latent = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    terminals = torch.tensor([[False, True, True, True], [False, False, False, True], [False, True, True, True]])
    masks = torch.tensor([[True, False, False, False], [True, True, True, False], [False, False, False, False]])
    assert risk_learning.distributed_collision_rate(latent, terminals, masks) == 0.5
    assert risk_learning.distributed_collision_rate(latent * 0.0, torch.zeros_like(terminals), masks) is None


def crash_config(**overrides):
    config = {
        "enabled": True,
        "rate_limit": 0.05,
        "tightening": None,
        "forecast_alpha": 0.5,
        "lambda_initial": 0.1,
        "lambda_learning_rate": 0.1,
        "lambda_max": None,
    }
    config.update(overrides)
    return config


def test_crash_lambda_follows_the_fixed_rate_limit():
    crash = risk_learning.CrashLagrangian(crash_config())
    crash.update(0.075)
    assert math.isclose(crash.multiplier, 0.1 + 0.1 * 0.5, rel_tol=1e-9)
    crash.update(0.025)
    assert math.isclose(crash.multiplier, 0.1, rel_tol=1e-9)
    assert crash.limit == 0.05


def test_crash_limit_only_tightens_down_to_its_rate_limit():
    crash = risk_learning.CrashLagrangian(crash_config(tightening=0.1))
    crash.update(0.4)
    assert math.isclose(crash.limit, 0.9 * 0.4, rel_tol=1e-9)
    crash.update(0.2)
    assert math.isclose(crash.limit, 0.9 * 0.3, rel_tol=1e-9)
    crash.update(0.9)
    assert math.isclose(crash.limit, 0.9 * 0.3, rel_tol=1e-9)
    for _ in range(50):
        crash.update(0.0)
    assert crash.limit == 0.05


def test_crash_state_round_trips():
    crash = risk_learning.CrashLagrangian(crash_config(tightening=0.1))
    crash.update(0.4)
    restored = risk_learning.CrashLagrangian(crash_config(tightening=0.1))
    restored.load_state_dict(crash.state_dict())
    assert restored.state_dict() == crash.state_dict()
