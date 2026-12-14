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
    cost_logits = safety_critic(torch.zeros(3, observation_width))
    assert cost_logits.shape == (3, ocean_torch.DISCRETE_ACTION_CLASS_COUNT)
    policy_logits, _ = policy(torch.zeros(3, observation_width))
    assert policy_logits.shape == cost_logits.shape


def test_safety_critic_starts_near_its_initial_cost_probability():
    safety_critic = ocean_torch.SafetyCritic(_env(), **_model_kwargs())
    observation_width = _env().ego_features + binding.OBS_VALID_COUNT_FEATURES

    cost_probabilities = torch.sigmoid(safety_critic(torch.zeros(2, observation_width)))

    torch.testing.assert_close(
        cost_probabilities,
        torch.full_like(cost_probabilities, ocean_torch.SAFETY_INITIAL_COST_PROBABILITY),
        atol=0.01,
        rtol=0.0,
    )


def test_expected_safety_cost_weights_each_action_cost_by_the_policy():
    cost_logits = torch.logit(torch.tensor([[0.2, 0.8], [0.5, 0.5]]))
    action_logits = torch.log(torch.tensor([[0.25, 0.75], [1.0, 1e-9]]))

    expected_cost = ocean_torch.expected_safety_cost(cost_logits, action_logits)

    torch.testing.assert_close(expected_cost, torch.tensor([0.65, 0.5]))


def test_safety_action_diagnostics_rank_the_taken_action_and_pick_the_safest_likely_action():
    cost_logits = torch.logit(torch.tensor([[0.4, 0.1, 0.3, 0.05]]))
    action_logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))

    diagnostics = ocean_torch.safety_action_diagnostics(
        cost_logits, torch.tensor([0]), action_logits, shadow_candidate_count=3
    )

    torch.testing.assert_close(diagnostics["action_cost"], torch.tensor([0.4]))
    assert diagnostics["lowest_cost_action"].tolist() == [3]
    assert diagnostics["policy_action_cost_rank"].tolist() == [4]
    torch.testing.assert_close(diagnostics["policy_action_excess_cost"], torch.tensor([0.35]))
    assert diagnostics["shadow_candidate_action"].tolist() == [[0, 1, 2]]
    assert diagnostics["shadow_action"].tolist() == [1]
    torch.testing.assert_close(diagnostics["shadow_cost"], torch.tensor([0.1]))
