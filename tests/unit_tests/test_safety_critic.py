from types import SimpleNamespace

import torch

from opengigaflow.ocean import torch as ocean_torch
from opengigaflow.ocean.drive import binding


def _env():
    return SimpleNamespace(
        ego_features=4,
        obs_slots_partners_n=0,
        partner_features=0,
        obs_slots_lane_kept=0,
        obs_slots_boundary_kept=0,
        lane_features=0,
        boundary_features=0,
        obs_slots_traffic_controls_n=0,
        traffic_control_features=2,
        num_reward_coefs=0,
        goal_dim=0,
        single_action_space=SimpleNamespace(shape=(2,)),
    )


def _model_kwargs():
    return {
        "ego_input_size": 8,
        "partner_input_size": 8,
        "lane_input_size": 8,
        "boundary_input_size": 8,
        "traffic_control_input_size": 8,
        "context_input_size": 8,
        "backbone_hidden_size": 16,
        "backbone_num_layers": 1,
        "critic_hidden_size": 8,
        "critic_num_layers": 1,
        "encoder_activation": "relu",
        "encoder_layer_norm": False,
        "backbone_activation": "relu",
        "backbone_layer_norm": False,
        "critic_head_layer_norm": False,
        "fp32_heads": False,
        "fused_slot_encoder": False,
    }


def test_safety_critic_is_independent_from_drive_policy():
    env = _env()
    kwargs = _model_kwargs()
    policy = ocean_torch.Drive(
        env,
        actor_hidden_size=8,
        actor_num_layers=1,
        actor_head_layer_norm=False,
        action_type="discrete",
        **kwargs,
    )
    safety_critic = ocean_torch.SafetyCritic(env, **kwargs)

    policy_parameter_ids = {id(parameter) for parameter in policy.parameters()}
    assert policy_parameter_ids.isdisjoint({id(parameter) for parameter in safety_critic.parameters()})

    observation_width = env.ego_features + binding.OBS_VALID_COUNT_FEATURES
    safety_action_values = safety_critic(torch.zeros(3, observation_width))
    assert safety_action_values.shape == (3, len(binding.JERK_LONG) * len(binding.JERK_LAT))
