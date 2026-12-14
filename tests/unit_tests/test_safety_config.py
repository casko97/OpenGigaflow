import pytest

from opengigaflow import APIUsageError

from opengigaflow.config_schema import normalize_opengigaflow_config, validate_opengigaflow_config
from opengigaflow.rl import load_config


def test_safety_config_defaults_to_a_disabled_three_second_cost_critic():
    config = load_config("opengigaflow", overrides=[])

    assert config["safety"] == {"enabled": False, "discount": 0.999, "rollout_capacity": 8, "positive_fraction": 0.5}


def test_safety_config_accepts_the_online_critic_override():
    config = load_config("opengigaflow", overrides=["safety.enabled=true", "safety.discount=0.99"])
    normalized = normalize_opengigaflow_config(config, "test")

    assert normalized["safety"]["enabled"] is True
    assert normalized["safety"]["discount"] == 0.99
    assert normalized["safety"]["rollout_capacity"] == 8
    assert normalized["safety"]["positive_fraction"] == 0.5
