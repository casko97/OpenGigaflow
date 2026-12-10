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


def test_load_safety_critic_restores_the_standalone_sidecar(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model_path = run_dir / "final_model.pt"
    model_path.write_bytes(b"")
    (run_dir / "config.yaml").write_text("safety: {}\n")
    torch.save({"safety_critic": {"state_dict": {"bias": torch.tensor(2.5)}}}, run_dir / "trainer_state.pt")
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

    with pytest.raises(APIUsageError, match="Safety critic state not found"):
        rl.load_safety_critic(_safety_load_args(model_path), SimpleNamespace(driver_env="driver-env"))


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


def test_safety_critic_trace_writes_predictions_and_outcomes(tmp_path):
    trace = rl.SafetyCriticTrace()
    trace.append(
        predictions=torch.tensor([0.2, 0.8]).numpy(),
        costs=torch.tensor([0.0, 1.0]).numpy(),
        agent_ids=torch.tensor([3, 4]).numpy(),
        step_index=7,
        terminals=torch.tensor([False, True]).numpy(),
        truncations=torch.tensor([False, False]).numpy(),
        ttc_seconds=torch.tensor([3.0, 1.0]).numpy(),
        clearance_meters=torch.tensor([4.0, 1.0]).numpy(),
        close_conflicts=torch.tensor([0.0, 1.0]).numpy(),
        active_hazards=torch.tensor([0.0, 1.0]).numpy(),
        action_q_available=torch.tensor([True, True]).numpy(),
        policy_actions=torch.tensor([2, 1]).numpy(),
        lowest_risk_actions=torch.tensor([2, 0]).numpy(),
        policy_action_ranks=torch.tensor([1, 3]).numpy(),
        policy_action_excess_costs=torch.tensor([0.0, 0.4]).numpy(),
        shadow_available=torch.tensor([True, True]).numpy(),
        shadow_actions=torch.tensor([2, 0]).numpy(),
        shadow_risks=torch.tensor([0.0, 0.2]).numpy(),
        shadow_candidate_actions=torch.tensor([[2, 1, 0], [0, 1, 2]]).numpy(),
        shadow_candidate_risks=torch.tensor([[0.0, 0.2, 0.4], [0.2, 0.4, 0.6]]).numpy(),
        shadow_candidate_probabilities=torch.tensor([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]]).numpy(),
    )
    trace_path = tmp_path / "safety_critic_trace.npz"

    trace.save(trace_path)

    with np.load(trace_path) as trace_file:
        np.testing.assert_allclose(trace_file["prediction"], [0.2, 0.8])
        assert trace_file["safety_cost"].tolist() == [0.0, 1.0]
        assert trace_file["agent_id"].tolist() == [3, 4]
        assert trace_file["step_index"].tolist() == [7, 7]
        assert trace_file["terminal"].tolist() == [False, True]
        assert trace_file["ttc_seconds"].tolist() == [3.0, 1.0]
        assert trace_file["clearance_meters"].tolist() == [4.0, 1.0]
        assert trace_file["close_conflict"].tolist() == [0.0, 1.0]
        assert trace_file["active_hazard"].tolist() == [0.0, 1.0]
        assert trace_file["action_q_available"].tolist() == [True, True]
        assert trace_file["policy_action"].tolist() == [2, 1]
        assert trace_file["lowest_risk_action"].tolist() == [2, 0]
        assert trace_file["policy_action_risk_rank"].tolist() == [1, 3]
        np.testing.assert_allclose(trace_file["policy_action_excess_risk"], [0.0, 0.4])
        assert trace_file["shadow_available"].tolist() == [True, True]
        assert trace_file["shadow_action"].tolist() == [2, 0]
        np.testing.assert_allclose(trace_file["shadow_risk"], [0.0, 0.2])
        assert trace_file["shadow_candidate_action"].tolist() == [[2, 1, 0], [0, 1, 2]]
        np.testing.assert_allclose(trace_file["shadow_candidate_risk"], [[0.0, 0.2, 0.4], [0.2, 0.4, 0.6]])
        np.testing.assert_allclose(trace_file["shadow_candidate_probability"], [[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]])
