from opengigaflow.config_schema import normalize_opengigaflow_config
from opengigaflow.rl import load_config


def test_safety_config_defaults_to_a_disabled_eight_rollout_fifo():
    config = load_config("opengigaflow", overrides=[])

    assert config["safety"] == {"enabled": False, "rollout_capacity": 8, "positive_fraction": 0.5}


def test_safety_config_accepts_the_online_critic_override():
    config = load_config("opengigaflow", overrides=["safety.enabled=true"])
    normalized = normalize_opengigaflow_config(config, "test")

    assert normalized["safety"]["enabled"] is True
    assert normalized["safety"]["rollout_capacity"] == 8
    assert normalized["safety"]["positive_fraction"] == 0.5
