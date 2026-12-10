"""Vehicle types: config validation, unchanged obs layout, seeded determinism and per-type metrics."""

import copy

import numpy as np
import pytest
import torch

import opengigaflow
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.ocean.drive import binding
from opengigaflow.ocean.drive.drive import REPLAY_FRAME_KEYS, Drive
from opengigaflow.ocean.evaluation_utils.evaluation_utils import reject_ego_obs_layout_change
from opengigaflow.ocean.torch import Drive as Policy
from opengigaflow.rl import load_config

MAP_DIR = "opengigaflow/resources/carla"
AGENTS_PER_ENV = 32
EPISODE_STEPS = 60
MIXED_WEIGHTS = {"generic": 0.2, "car": 0.3, "van": 0.1, "truck": 0.1, "bus": 0.1, "tractor_trailer": 0.2}


def _configured_vehicle_types(weights):
    vehicle_types = copy.deepcopy(load_config("opengigaflow", overrides=[])["env"]["vehicle_types"])
    for vehicle_type in vehicle_types:
        vehicle_type["weight"] = weights.get(vehicle_type["name"], 0.0)
    return vehicle_types


def _kwargs(**overrides):
    kwargs = {
        "num_agents": AGENTS_PER_ENV,
        "min_agents_per_env": AGENTS_PER_ENV,
        "max_agents_per_env": AGENTS_PER_ENV,
        "num_maps": 1,
        "map_dir": MAP_DIR,
        "simulation_mode": "gigaflow",
        "scenario_length": EPISODE_STEPS,
        "resample_frequency": 0,
        "termination_mode": 0,
        "stagger_first_episode": False,
        "seed": 5,
    }
    kwargs.update(overrides)
    return kwargs


def _mixed_kwargs(**overrides):
    return _kwargs(vehicle_types=_configured_vehicle_types(MIXED_WEIGHTS), control_limit_scale_spread=1.3, **overrides)


def _rollout(env):
    rng = np.random.default_rng(0)
    observations = [env.reset(seed=5)[0].copy()]
    infos = []
    for _ in range(EPISODE_STEPS + 1):
        actions = rng.uniform(-1.0, 1.0, (AGENTS_PER_ENV, 2)).astype(np.float32)
        observation, _, _, _, info = env.step(actions)
        observations.append(observation.copy())
        infos += info
    states = env.get_global_agent_state(include_static=True)
    env.close()
    return np.stack(observations), states, infos


def test_python_side_vehicle_type_validation():
    generic_last = _configured_vehicle_types({"generic": 1.0})[::-1]
    with pytest.raises(ValueError, match="generic"):
        Drive(**_kwargs(vehicle_types=generic_last, config_only=True))
    duplicated = _configured_vehicle_types({"generic": 1.0})
    duplicated[1]["name"] = "generic"
    with pytest.raises(ValueError, match="unique"):
        Drive(**_kwargs(vehicle_types=duplicated, config_only=True))
    reversed_range = _configured_vehicle_types({"generic": 1.0})
    reversed_range[1]["length_m"] = [5.0, 4.0]
    with pytest.raises(ValueError, match="length_m"):
        Drive(**_kwargs(vehicle_types=reversed_range, config_only=True))
    rig_without_geometry = _configured_vehicle_types({"tractor_trailer": 1.0})
    del rig_without_geometry[-1]["trailer_length_m"]
    with pytest.raises(ValueError, match="trailer_length_m"):
        Drive(**_kwargs(vehicle_types=rig_without_geometry, config_only=True))
    with pytest.raises(ValueError, match="gigaflow"):
        Drive(**_mixed_kwargs(simulation_mode="replay", config_only=True))
    with pytest.raises(ValueError, match="control_limit_scale_spread"):
        Drive(**_kwargs(control_limit_scale_spread=0.5, config_only=True))


def test_c_side_rejects_out_of_bounds_types():
    long_hitch = _configured_vehicle_types({"tractor_trailer": 1.0})
    long_hitch[-1]["hitch_offset_m"] = [1.5, 3.5]
    with pytest.raises(ValueError, match="hitch_offset_m"):
        Drive(**_kwargs(vehicle_types=long_hitch))
    hard_brake = _configured_vehicle_types({"car": 1.0})
    hard_brake[1]["max_brake_mps2"] = 7.0
    with pytest.raises(ValueError, match="max_brake_mps2"):
        Drive(**_kwargs(vehicle_types=hard_brake))


def test_schema_checks_the_type_table():
    args = load_config("opengigaflow", overrides=[])
    args["env"]["vehicle_types"][2]["width_m"] = [2.2, 1.9]
    with pytest.raises(opengigaflow.APIUsageError, match="width_m"):
        validate_opengigaflow_config(args, "test")
    args = load_config("opengigaflow", overrides=[])
    args["env"]["vehicle_types"] = args["env"]["vehicle_types"][1:]
    with pytest.raises(opengigaflow.APIUsageError, match="generic"):
        validate_opengigaflow_config(args, "test")
    args = load_config("opengigaflow", overrides=[])
    args["env"]["simulation_mode"] = "replay"
    args["env"]["vehicle_types"][-1]["weight"] = 0.5
    with pytest.raises(opengigaflow.APIUsageError, match="articulated"):
        validate_opengigaflow_config(args, "test")


def test_vehicle_types_keep_the_observation_layout():
    plain = Drive(**_kwargs(config_only=True))
    mixed = Drive(**_mixed_kwargs(config_only=True))
    assert mixed.num_obs == plain.num_obs


def test_mixed_types_are_seed_deterministic():
    first_obs, first_states, _ = _rollout(Drive(**_mixed_kwargs()))
    second_obs, second_states, _ = _rollout(Drive(**_mixed_kwargs()))
    np.testing.assert_array_equal(first_obs, second_obs)
    for key in ("x", "y", "heading", "length", "width"):
        np.testing.assert_array_equal(first_states[key], second_states[key])


def test_per_type_metrics_are_reported():
    _, _, infos = _rollout(Drive(**_mixed_kwargs()))
    assert infos, "the episode should have ended and logged"
    info = infos[0]
    shares = {name: info[f"vehicle_type/{name}/share"] for name in MIXED_WEIGHTS}
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-4)
    assert shares["tractor_trailer"] > 0.0
    for name, share in shares.items():
        if share > 0.0:
            assert 0.0 <= info[f"vehicle_type/{name}/collision_rate"] <= 1.0
            assert 0.0 <= info[f"vehicle_type/{name}/offroad_rate"] <= 1.0
            assert np.isfinite(info[f"vehicle_type/{name}/episode_return"])
    assert "trailer_collision_rate" in info


def test_disabled_randomization_spawns_only_generic_agents():
    _, states, infos = _rollout(Drive(**_mixed_kwargs(vehicle_randomization=False)))
    assert len(states["x"]) == AGENTS_PER_ENV  # no trailer slots
    assert infos and not any(key.startswith("vehicle_type/") for key in infos[0])


def test_replay_frames_link_trailers_to_their_tractors():
    env = Drive(**_kwargs(vehicle_types=_configured_vehicle_types({"tractor_trailer": 1.0})))
    env.reset(seed=5)
    env._initialize_replay_captures()
    frame_arrays = env._replay_frame_arrays
    env.get_obs_html_frame(*(frame_arrays[key] for key in REPLAY_FRAME_KEYS))
    agent_rows = frame_arrays["agent_i32"][0]
    tractor_indices = agent_rows[:, binding.AGENT_I32_RIG_TRACTOR_IDX]
    trailer_rows = np.flatnonzero((tractor_indices >= 0) & (agent_rows[:, 2] == 1))
    env.close()
    assert trailer_rows.size > 0
    linked_tractors = tractor_indices[trailer_rows]
    assert np.unique(linked_tractors).size == linked_tractors.size
    assert np.all(agent_rows[linked_tractors, 3] == 1)
    assert np.all(tractor_indices[linked_tractors] == -1)


def test_extended_ego_inputs_extend_the_ego_block():
    base = Drive(**_kwargs(config_only=True))
    extended = Drive(**_kwargs(obs_ego_inputs="extended", config_only=True))
    added_features = binding.EGO_CONTROL_LIMIT_FEATURES + binding.EGO_TRAILER_FEATURES
    assert base.ego_features == binding.EGO_FEATURES
    assert extended.ego_features == base.ego_features + added_features
    assert extended.num_obs - base.num_obs == added_features
    with pytest.raises(ValueError, match="obs_ego_inputs"):
        Drive(**_kwargs(obs_ego_inputs="legacy", config_only=True))


def test_policy_runs_on_the_extended_ego_block():
    policy_config = load_config("opengigaflow", overrides=["env.obs_ego_inputs=extended"])["policy"]
    env = Drive(**_mixed_kwargs(obs_ego_inputs="extended"))
    observations, _ = env.reset(seed=5)
    policy = Policy(env, **policy_config)
    logits, value = policy(torch.from_numpy(observations))
    env.close()
    assert logits.shape[0] == value.shape[0] == AGENTS_PER_ENV
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    trailer_columns = observations[:, binding.EGO_FEATURES + binding.EGO_CONTROL_LIMIT_FEATURES]
    assert set(np.unique(trailer_columns)) == {0.0, 1.0}


def test_checkpoint_ego_inputs_must_match_the_request():
    config_env = load_config("opengigaflow", overrides=["env.obs_ego_inputs=extended"])["env"]
    old_checkpoint_env = {"obs_traffic_light_yellow_remaining": True}
    reject_ego_obs_layout_change({"obs_ego_inputs": "base"}, old_checkpoint_env, "old/config.yaml")
    with pytest.raises(opengigaflow.APIUsageError, match="obs_ego_inputs=extended does not match"):
        reject_ego_obs_layout_change(config_env, old_checkpoint_env, "old/config.yaml")
    extended_checkpoint_env = {"obs_ego_inputs": "extended"}
    reject_ego_obs_layout_change(config_env, extended_checkpoint_env, "new/config.yaml")
    with pytest.raises(opengigaflow.APIUsageError, match="set env.obs_ego_inputs=extended"):
        reject_ego_obs_layout_change({"obs_ego_inputs": "base"}, extended_checkpoint_env, "new/config.yaml")
