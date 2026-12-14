import math

import pytest
import torch

from opengigaflow import risk as risk_learning


def lagrangian_config(**overrides):
    config = {
        "enabled": True,
        "lambda_initial": 1.0,
        "lambda_learning_rate": 0.1,
        "threshold_mode": "fixed",
        "cost_limit": 0.01,
        "ewaf_alpha": 0.1,
        "ewaf_catchup_alpha": 0.5,
        "ewaf_catchup_band": 0.5,
        "ewaf_tightening": 0.1,
        "min_cost_limit": 0.001,
    }
    config.update(overrides)
    return config


def test_lambda_starts_at_its_initial_value():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(lambda_initial=2.5), "cpu")
    assert math.isclose(lagrangian.multiplier, 2.5, rel_tol=1e-5)


@pytest.mark.parametrize("measured_risk,direction", [(0.05, 1.0), (0.001, -1.0)])
def test_lambda_moves_toward_the_threshold(measured_risk, direction):
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(), "cpu")
    initial = lagrangian.multiplier
    stats = lagrangian.update(measured_risk)
    assert direction * (lagrangian.multiplier - initial) > 0.0
    assert stats["risk_threshold"] == 0.01


def test_ewaf_forecast_catches_up_outside_the_band():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewaf"), "cpu")
    lagrangian.update(0.011)
    assert math.isclose(lagrangian.risk_forecast, 0.01 + 0.1 * 0.001, rel_tol=1e-9)
    forecast = lagrangian.risk_forecast
    lagrangian.update(0.05)
    assert math.isclose(lagrangian.risk_forecast, forecast + 0.5 * (0.05 - forecast), rel_tol=1e-9)


def test_ewaf_threshold_tightens_below_the_forecast_down_to_its_floor():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewaf"), "cpu")
    assert math.isclose(lagrangian.threshold(), 0.9 * 0.01)
    lagrangian.risk_forecast = 0.0005
    assert lagrangian.threshold() == 0.001


def test_combined_advantage_weighs_standardized_terms_by_lambda():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(lambda_initial=3.0), "cpu")
    masks = torch.tensor([[True, True, True, False]])
    task = torch.tensor([[1.0, 2.0, 3.0, 99.0]])
    risk = torch.tensor([[0.3, 0.1, 0.2, 99.0]])
    combined = lagrangian.combine_advantages(task, risk, masks)
    task_standardized = torch.tensor([-1.0, 0.0, 1.0]) / math.sqrt(2.0 / 3.0)
    risk_standardized = torch.tensor([1.0, -1.0, 0.0]) / math.sqrt(2.0 / 3.0)
    expected = (task_standardized - 3.0 * risk_standardized) / 4.0
    torch.testing.assert_close(combined[0, :3], expected, rtol=1e-4, atol=1e-5)
    assert combined[0, 3].item() == 0.0


def test_state_round_trips():
    lagrangian = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewaf"), "cpu")
    lagrangian.update(0.05)
    restored = risk_learning.RiskLagrangian(lagrangian_config(threshold_mode="ewaf"), "cpu")
    restored.load_state_dict(lagrangian.state_dict())
    assert restored.multiplier == lagrangian.multiplier
    assert restored.risk_forecast == lagrangian.risk_forecast
