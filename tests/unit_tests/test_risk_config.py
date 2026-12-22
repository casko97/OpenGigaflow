import pytest

import opengigaflow
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.rl import load_config


def risk_config(*overrides):
    return load_config("opengigaflow", overrides=list(overrides))


def test_defaults_leave_risk_off_and_validate():
    args = risk_config()
    assert not args["risk"]["enabled"]
    assert not args["risk"]["lagrangian"]["enabled"]
    validate_opengigaflow_config(args, "test")


@pytest.mark.parametrize("threshold_mode", ["fixed", "ewma", "ewaf"])
@pytest.mark.parametrize("critic_type", ["state_value", "action_value"])
def test_full_risk_setup_validates(critic_type, threshold_mode):
    args = risk_config(
        "risk.enabled=true",
        f"risk.critic_type={critic_type}",
        "risk.exclude_hazard_rewards=true",
        "risk.lagrangian.enabled=true",
        f"risk.lagrangian.threshold_mode={threshold_mode}",
    )
    validate_opengigaflow_config(args, "test")


@pytest.mark.parametrize(
    "overrides,message",
    [
        (["risk.lagrangian.enabled=true"], "requires risk.enabled"),
        (["risk.enabled=true", "risk.exclude_hazard_rewards=true"], "requires risk.lagrangian.enabled"),
        (["risk.enabled=true", "risk.latent_weight=0", "risk.transient_weight=0"], "must not both be 0"),
        (["risk.lagrangian.lambda_max=0.5"], "must not exceed risk.lagrangian.lambda_max"),
        (["risk.lagrangian.min_cost_limit=0.01"], "must not exceed risk.lagrangian.cost_limit"),
        (["risk.lagrangian.ewma_catchup_alpha=0.01"], "must be at least ewma_alpha"),
        (["risk.lagrangian.ewaf_weight_floor=0.5"], "must be below 0.5"),
        (["risk.lagrangian.crash.enabled=true"], "requires risk.lagrangian.enabled"),
        (["risk.lagrangian.crash.rate_limit=1.0"], "must be below 1"),
        (["risk.lagrangian.crash.tightening=1.0"], "must be below 1"),
        (["risk.lagrangian.crash.lambda_max=0.05"], "must not exceed risk.lagrangian.crash.lambda_max"),
        (["risk.lagrangian.gap_smoothing_alpha=0"], "must be above 0"),
        (["risk.lagrangian.crash.gap_smoothing_alpha=0"], "must be above 0"),
        (["risk.lagrangian.lambda_min=2.0"], "must be at least risk.lagrangian.lambda_min"),
        (["risk.lagrangian.crash.lambda_min=0.5"], "must be at least risk.lagrangian.crash.lambda_min"),
        (["risk.fit_fraction=0"], "must be above 0"),
        (["risk.fit_fraction=1.5"], r"must be in \[0, 1\]"),
        (["risk.ttc_warning_seconds=1.0"], "must be at least risk.ttc_threshold_seconds"),
        (["risk.tcn_channels=[]"], "non-empty list"),
        (["risk.enabled=true", "env.collision_behavior=ignore"], "must be stop when risk.enabled"),
        (
            ["risk.enabled=true", "risk.critic_type=action_value", "policy.action_type=continuous"],
            "requires policy.action_type=discrete",
        ),
    ],
)
def test_invalid_risk_combinations_are_rejected(overrides, message):
    args = risk_config(*overrides)
    with pytest.raises(opengigaflow.APIUsageError, match=message):
        validate_opengigaflow_config(args, "test")


def test_contact_transient_cost_is_opt_in():
    assert risk_config()["risk"]["transient_cost"] == "graded"
    args = risk_config("risk.enabled=true", "risk.transient_cost=contact")
    assert args["risk"]["transient_cost"] == "contact"
    validate_opengigaflow_config(args, "test")


def test_unknown_critic_type_is_rejected_at_load():
    with pytest.raises(opengigaflow.APIUsageError, match="critic_type"):
        risk_config("risk.critic_type=distributional")
