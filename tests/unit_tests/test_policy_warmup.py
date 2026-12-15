"""A run from given policy weights warms up its critics only, then resumes into joint training."""

import pytest
import torch

import opengigaflow
from opengigaflow import rl
from opengigaflow.config_schema import validate_opengigaflow_config, validate_opengigaflow_resources


SEED = 42
BPTT_HORIZON = 64
WARMUP_EPOCHS = 2
LAMBDA_INITIAL = 0.1


def warmup_config(run_dir, initial_policy_path, stop_after_epochs, risk_enabled):
    args = rl.load_config("opengigaflow", overrides=[])
    args["vec"].update({"backend": "Serial", "num_envs": 2, "seed": SEED})
    args["env"].update(
        {
            "num_agents": 16,
            "min_agents_per_env": 16,
            "max_agents_per_env": 16,
            "num_maps": 2,
            "allow_map_subset": True,
            "map_dir": "opengigaflow/resources/carla",
            "scenario_length": BPTT_HORIZON,
            "stagger_first_episode": False,
        }
    )
    args["policy"].update(
        {
            "ego_input_size": 16,
            "partner_input_size": 16,
            "lane_input_size": 16,
            "boundary_input_size": 16,
            "traffic_control_input_size": 16,
            "context_input_size": 16,
            "backbone_hidden_size": 32,
            "actor_hidden_size": 16,
            "critic_hidden_size": 16,
            "fused_slot_encoder": False,
        }
    )
    args["risk"]["enabled"] = risk_enabled
    args["risk"]["lagrangian"].update({"enabled": risk_enabled, "lambda_initial": LAMBDA_INITIAL})
    args["train"].update(
        {
            "device": "cpu",
            "precision": "float32",
            "compile": False,
            "seed": SEED,
            "data_dir": str(run_dir),
            "bptt_horizon": BPTT_HORIZON,
            "minibatch_size": 512,
            "max_minibatch_size": 512,
            "checkpoint_interval": 1,
            "render": False,
            "initial_policy_path": str(initial_policy_path),
            "policy_warmup_epochs": WARMUP_EPOCHS,
            "stop_after_epochs": stop_after_epochs,
        }
    )
    return args


def train_and_load_state(args):
    rl.train("opengigaflow", args=args)
    return torch.load(f"{args['train']['data_dir']}/trainer_state.pt", map_location="cpu", weights_only=False)


def split_weights(policy_state):
    actor = {name: weight for name, weight in policy_state.items() if "critic" not in name}
    critic = {name: weight for name, weight in policy_state.items() if "critic" in name}
    return actor, critic


def all_equal(weights, reference):
    return all(torch.equal(weight, reference[name]) for name, weight in weights.items())


@pytest.fixture
def initial_policy_path(tmp_path, monkeypatch):
    monkeypatch.setattr(rl, "bind_process_to_gpu_numa_node", lambda *args, **kwargs: False)
    path = tmp_path / "initial_policy.pt"
    args = warmup_config(tmp_path, path, 1, risk_enabled=False)
    vecenv = rl.load_env(args)
    torch.manual_seed(SEED + 1)
    torch.save(rl.load_policy(args, vecenv).state_dict(), path)
    vecenv.close()
    return path


def test_warmup_trains_only_the_critics_and_a_relaunch_resumes(tmp_path, initial_policy_path):
    initial_actor, initial_critic = split_weights(torch.load(initial_policy_path))
    run_dir = tmp_path / "run"

    warm = train_and_load_state(warmup_config(run_dir, initial_policy_path, WARMUP_EPOCHS, risk_enabled=True))
    warm_actor, warm_critic = split_weights(warm["policy_state_dict"])
    assert warm["epoch"] == WARMUP_EPOCHS
    assert all_equal(warm_actor, initial_actor)
    assert not all_equal(warm_critic, initial_critic)
    assert warm["risk_state"]["lagrangian"]["multiplier"] == LAMBDA_INITIAL

    joint = train_and_load_state(warmup_config(run_dir, initial_policy_path, 1, risk_enabled=True))
    joint_actor, _ = split_weights(joint["policy_state_dict"])
    assert joint["epoch"] == WARMUP_EPOCHS + 1
    assert not all_equal(joint_actor, warm_actor)
    assert joint["risk_state"]["lagrangian"]["multiplier"] != LAMBDA_INITIAL


def test_separate_crash_lambda_waits_for_the_warmup_and_resumes(tmp_path, initial_policy_path):
    run_dir = tmp_path / "run"
    states = []
    for stop_after_epochs in (WARMUP_EPOCHS, 1, 1):
        args = warmup_config(run_dir, initial_policy_path, stop_after_epochs, risk_enabled=True)
        args["risk"]["lagrangian"]["crash"].update({"enabled": True, "lambda_initial": LAMBDA_INITIAL})
        states.append(train_and_load_state(args)["risk_state"]["crash_lagrangian"])
    assert states[0]["multiplier"] == LAMBDA_INITIAL
    assert states[1]["multiplier"] != LAMBDA_INITIAL
    assert (
        abs(states[2]["multiplier"] - states[1]["multiplier"])
        <= args["risk"]["lagrangian"]["crash"]["lambda_learning_rate"]
    )


def test_risk_does_not_change_the_warmed_up_policy_and_value_network(tmp_path, initial_policy_path, monkeypatch):
    build_risk_critic = rl.risk_learning.build_risk_critic

    def build_with_forked_rng(*args):
        # its initialization draws from the CPU stream, which also samples the actions when training on the CPU
        with torch.random.fork_rng(devices=[]):
            return build_risk_critic(*args)

    monkeypatch.setattr(rl.risk_learning, "build_risk_critic", build_with_forked_rng)
    states = [
        train_and_load_state(
            warmup_config(tmp_path / f"risk_{risk_enabled}", initial_policy_path, WARMUP_EPOCHS, risk_enabled)
        )
        for risk_enabled in (False, True)
    ]
    assert all_equal(states[0]["policy_state_dict"], states[1]["policy_state_dict"])


def test_initial_policy_path_is_validated(tmp_path):
    args = rl.load_config("opengigaflow", overrides=["train.initial_policy_path=a.pt", "load_model_path=b.pt"])
    with pytest.raises(opengigaflow.APIUsageError, match="cannot be combined with load_model_path"):
        validate_opengigaflow_config(args, "test")
    args["load_model_path"] = None
    args["env"]["map_dir"] = "opengigaflow/resources/carla"
    args["env"].update({"num_maps": 1, "allow_map_subset": True})
    args["train"]["initial_policy_path"] = str(tmp_path / "missing.pt")
    with pytest.raises(opengigaflow.APIUsageError, match="checkpoint does not exist"):
        validate_opengigaflow_resources(args, "test")
