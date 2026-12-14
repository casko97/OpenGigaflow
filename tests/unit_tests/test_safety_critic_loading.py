from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from opengigaflow import APIUsageError, rl
from opengigaflow.ocean.evaluation_utils import evaluation_utils


class TinySafetyCritic(torch.nn.Module):
    def __init__(self, environment, **kwargs):
        super().__init__()
        self.environment = environment
        self.kwargs = kwargs
        self.bias = torch.nn.Parameter(torch.zeros(()))


class LegacySafetyCritic(torch.nn.Module):
    def __init__(self, environment, action_count, **kwargs):
        super().__init__()
        self.environment = environment
        self.action_count = action_count
        self.risk_head = torch.nn.Linear(3, action_count)


def _safety_load_args(model_path, enabled=True):
    return {
        "safety": {"enabled": enabled},
        "load_model_path": str(model_path),
        "train": {"device": "cpu"},
        "policy": {
            "actor_hidden_size": 32,
            "actor_num_layers": 2,
            "actor_head_layer_norm": True,
            "action_type": "discrete",
            "backbone_hidden_size": 16,
        },
    }


def test_load_safety_critic_restores_the_sidecar_of_the_evaluated_checkpoint(tmp_path, monkeypatch):
    models_dir = tmp_path / "run" / "models"
    models_dir.mkdir(parents=True)
    model_path = models_dir / "model_opengigaflow_000004.pt"
    model_path.write_bytes(b"")
    torch.save({"bias": torch.tensor(2.5)}, models_dir / "safety_critic_model_opengigaflow_000004.pt")
    torch.save({"bias": torch.tensor(9.0)}, models_dir / "safety_critic_final_model.pt")
    monkeypatch.setattr(rl.drive_torch, "SafetyCritic", TinySafetyCritic)
    torch_load = torch.load
    load_locations = []

    def record_load_location(*args, **kwargs):
        load_locations.append(kwargs["map_location"])
        return torch_load(*args, **kwargs)

    monkeypatch.setattr(rl.torch, "load", record_load_location)

    critic = rl.load_safety_critic(_safety_load_args(model_path), SimpleNamespace(driver_env="driver-env"))

    assert isinstance(critic, TinySafetyCritic)
    assert critic.environment == "driver-env"
    assert critic.kwargs == {"backbone_hidden_size": 16}
    assert critic.bias.item() == 2.5
    assert load_locations == ["cpu"]


def test_load_safety_critic_keeps_scalar_sidecars_evaluable(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model_path = run_dir / "final_model.pt"
    model_path.write_bytes(b"")
    (run_dir / "config.yaml").write_text("safety: {}\n")
    legacy = LegacySafetyCritic("driver-env", action_count=1)
    torch.save({"safety_critic": {"state_dict": legacy.state_dict()}}, run_dir / "trainer_state.pt")
    monkeypatch.setattr(rl.drive_torch, "SafetyCritic", LegacySafetyCritic)

    critic = rl.load_safety_critic(_safety_load_args(model_path), SimpleNamespace(driver_env="driver-env"))

    assert critic.action_count == 1


def test_load_safety_critic_is_absent_for_policy_only_checkpoint(tmp_path):
    model_path = tmp_path / "final_model.pt"
    model_path.write_bytes(b"")

    assert rl.load_safety_critic(_safety_load_args(model_path, enabled=False), SimpleNamespace()) is None


def test_load_safety_critic_requires_a_sidecar_for_safety_enabled_checkpoint(tmp_path):
    model_path = tmp_path / "final_model.pt"
    model_path.write_bytes(b"")

    with pytest.raises(APIUsageError, match="Safety critic weights not found"):
        rl.load_safety_critic(_safety_load_args(model_path), SimpleNamespace(driver_env="driver-env"))


def test_stale_sidecars_are_removed_with_their_checkpoints(tmp_path):
    current_model_path = tmp_path / "model_opengigaflow_000008.pt"
    for name in ("safety_critic_model_opengigaflow_000004.pt", "safety_critic_model_opengigaflow_000008.pt"):
        (tmp_path / name).write_bytes(b"")

    rl.remove_stale_safety_critic_sidecars(str(tmp_path), "model_*.pt", str(current_model_path))

    assert sorted(path.name for path in tmp_path.iterdir()) == ["safety_critic_model_opengigaflow_000008.pt"]
    assert rl.safety_critic_sidecar_path(str(current_model_path)) == str(
        tmp_path / "safety_critic_model_opengigaflow_000008.pt"
    )


def test_checkpoint_safety_configuration_enables_evaluation_loading(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model_path = run_dir / "final_model.pt"
    model_path.write_bytes(b"")
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({"policy": {}, "env": {}, "policy_name": "DrivePolicy", "safety": {"enabled": True}})
    )
    eval_args = {"load_model_path": str(model_path), "policy": {}, "env": {}, "safety": {"enabled": False}}

    loaded_args, _ = evaluation_utils.load_checkpoint_architecture(eval_args)

    assert loaded_args["safety"]["enabled"] is True


def _trace_columns():
    return {
        "safety_value": np.array([0.2, 0.8]),
        "task_value": np.array([1.0, -1.0]),
        "ttc_seconds": np.array([3.0, 1.0]),
        "clearance_meters": np.array([4.0, 1.0]),
        "safety_cost": np.array([0.0, 1.0]),
        "collision": np.array([0.0, 1.0]),
        "offroad": np.array([0.0, 0.0]),
        "close_conflict": np.array([0.0, 0.0]),
        "active_hazard": np.array([0.0, 1.0]),
        "terminal": np.array([False, True]),
        "truncation": np.array([False, False]),
        "agent_id": np.array([3, 4]),
        "decision_mask": np.array([True, True]),
    }


def test_safety_critic_trace_writes_columns_dt_and_gamma(tmp_path):
    trace = rl.SafetyCriticTrace(dt_seconds=0.1, gamma_c=0.9)
    trace.append(7, **_trace_columns())
    trace_path = tmp_path / "safety_critic_trace.npz"

    trace.save(trace_path)

    with np.load(trace_path) as trace_file:
        np.testing.assert_allclose(trace_file["safety_value"], [0.2, 0.8])
        assert trace_file["task_value"].tolist() == [1.0, -1.0]
        assert trace_file["collision"].tolist() == [0.0, 1.0]
        assert trace_file["agent_id"].tolist() == [3, 4]
        assert trace_file["step_index"].tolist() == [7, 7]
        assert trace_file["terminal"].tolist() == [False, True]
        assert float(trace_file["dt_seconds"]) == 0.1
        assert float(trace_file["gamma_c"]) == 0.9


def test_safety_critic_trace_rejects_missing_columns():
    trace = rl.SafetyCriticTrace(dt_seconds=0.1, gamma_c=0.9)
    columns = _trace_columns()
    columns.pop("offroad")

    with pytest.raises(ValueError, match="trace columns"):
        trace.append(0, **columns)
