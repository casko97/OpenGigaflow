import pytest

from opengigaflow import APIUsageError

from opengigaflow.config_schema import normalize_opengigaflow_config, validate_opengigaflow_config
from opengigaflow.rl import load_config


def test_safety_config_defaults_to_a_disabled_three_second_cost_critic():
    config = load_config("opengigaflow", overrides=[])

    assert config["safety"] == {"enabled": False, "horizon_seconds": 3.0, "gae_lambda": 0.95, "learning_rate": 0.0003}


def test_safety_config_accepts_the_online_critic_override():
    config = load_config("opengigaflow", overrides=["safety.enabled=true", "safety.horizon_seconds=1.5"])
    normalized = normalize_opengigaflow_config(config, "test")

    assert normalized["safety"]["enabled"] is True
    assert normalized["safety"]["horizon_seconds"] == 1.5


@pytest.mark.parametrize("override", ["safety.horizon_seconds=0", "safety.gae_lambda=1.5", "safety.learning_rate=-1"])
def test_safety_config_rejects_invalid_values(override):
    config = normalize_opengigaflow_config(load_config("opengigaflow", overrides=[override]), "test")

    with pytest.raises(APIUsageError, match="safety"):
        validate_opengigaflow_config(config, "test")


def test_safety_critic_requires_a_discrete_policy():
    config = load_config("opengigaflow", overrides=["safety.enabled=true", "policy.action_type=continuous"])
    config = normalize_opengigaflow_config(config, "test")

    with pytest.raises(APIUsageError, match="safety.enabled"):
        validate_opengigaflow_config(config, "test")
