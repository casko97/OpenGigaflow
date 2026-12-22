import contextlib

import pytest
import torch

from opengigaflow import risk as risk_learning
from opengigaflow.ocean import torch as drive_torch
from opengigaflow.ocean.drive import binding
from opengigaflow.ocean.drive.drive import Drive
from opengigaflow.rl import load_config

HISTORY_STEPS = 4
WINDOW_COUNT = 3


def build_critic(critic_type):
    args = load_config("opengigaflow", overrides=[f"risk.critic_type={critic_type}", "policy.fused_slot_encoder=false"])
    args["risk"]["history_steps"] = HISTORY_STEPS
    env = Drive(config_only=True)
    torch.manual_seed(0)
    critic = risk_learning.build_risk_critic(args["risk"], args["policy"], env, "cpu")
    return critic, env.single_observation_space.shape[0]


@pytest.mark.parametrize(
    "critic_type,action_columns",
    [("state_value", 1), ("action_value", drive_torch.DISCRETE_ACTION_CLASS_COUNT)],
)
def test_output_shapes_and_initial_cost(critic_type, action_columns):
    critic, observation_size = build_critic(critic_type)
    windows = torch.zeros(WINDOW_COUNT, HISTORY_STEPS, observation_size)
    lengths = torch.full((WINDOW_COUNT,), HISTORY_STEPS - 1)
    cost_logits = critic(windows, lengths)
    assert cost_logits.shape == (WINDOW_COUNT, drive_torch.RISK_COMPONENT_COUNT, action_columns)
    action_logits = torch.zeros(WINDOW_COUNT, drive_torch.DISCRETE_ACTION_CLASS_COUNT)
    values = drive_torch.risk_component_values(cost_logits, action_logits)
    assert values.shape == (WINDOW_COUNT, drive_torch.RISK_COMPONENT_COUNT)
    torch.testing.assert_close(values, torch.full_like(values, 0.01), atol=0.005, rtol=0.0)


def test_temporal_blocks_are_causal():
    block = drive_torch.CausalTemporalBlock(in_channels=3, out_channels=5, kernel_size=2, dilation=2)
    sequence = torch.randn(2, 3, 6)
    changed_future = sequence.clone()
    changed_future[:, :, 4:] = torch.randn(2, 3, 2)
    torch.testing.assert_close(block(sequence)[:, :, :4], block(changed_future)[:, :, :4])


def test_steps_before_the_episode_start_are_ignored():
    critic, _ = build_critic("state_value")
    embeddings = torch.randn(1, HISTORY_STEPS, critic.embedding_size)
    other_past = embeddings.clone()
    other_past[:, :2] = torch.randn(1, 2, critic.embedding_size)
    lengths = torch.tensor([1])
    torch.testing.assert_close(critic.risk_logits(embeddings, lengths), critic.risk_logits(other_past, lengths))
    full_lengths = torch.tensor([HISTORY_STEPS - 1])
    assert not torch.allclose(
        critic.risk_logits(embeddings, full_lengths), critic.risk_logits(other_past, full_lengths)
    )


def test_action_value_is_the_policy_average_and_fits_the_taken_action():
    cost_logits = torch.tensor([[[0.0, 2.0, -2.0]]]).expand(1, 2, 3).clone()
    action_logits = torch.log(torch.tensor([[0.5, 0.25, 0.25]]))
    expected = 0.5 * 0.5 + 0.25 * torch.sigmoid(torch.tensor(2.0)) + 0.25 * torch.sigmoid(torch.tensor(-2.0))
    values = drive_torch.risk_component_values(cost_logits, action_logits)
    torch.testing.assert_close(values, expected.expand(1, 2))
    fit_logits = drive_torch.taken_cost_logits(cost_logits, torch.tensor([1]))
    torch.testing.assert_close(fit_logits, torch.full((1, 2), 2.0))


def test_horizons_and_weights_follow_the_component_indices():
    critic, _ = build_critic("state_value")
    assert critic.component_horizon_seconds[binding.RISK_LATENT_IDX].item() == 3.0
    assert critic.component_horizon_seconds[binding.RISK_TRANSIENT_IDX].item() == 1.0


def test_segment_sequences_match_one_window_per_row():
    critic, observation_size = build_critic("action_value")
    segment_count, rollout_steps = 2, 5
    generator = torch.Generator().manual_seed(3)
    sequences = torch.rand(segment_count, HISTORY_STEPS - 1 + rollout_steps, observation_size, generator=generator)
    lengths = torch.randint(0, HISTORY_STEPS, (segment_count, rollout_steps), generator=generator)
    segment_logits = critic(sequences, lengths)
    for segment_idx in range(segment_count):
        for step_idx in range(rollout_steps):
            window = sequences[segment_idx : segment_idx + 1, step_idx : step_idx + HISTORY_STEPS]
            window_logits = critic(window, lengths[segment_idx : segment_idx + 1, step_idx : step_idx + 1])
            torch.testing.assert_close(segment_logits[segment_idx * rollout_steps + step_idx], window_logits[0])


@pytest.mark.parametrize("fit_fraction,expected_updates", [(1.0, 4), (0.5, 2)])
def test_fit_fraction_fits_that_share_of_the_segments(fit_fraction, expected_updates):
    segment_count, rollout_steps, minibatch_segments = 8, 3, 2
    args = load_config("opengigaflow", overrides=["policy.fused_slot_encoder=false", "train.compile=false"])
    args["risk"].update({"history_steps": HISTORY_STEPS, "fit_fraction": fit_fraction})
    args["train"]["device"] = "cpu"
    env = Drive(config_only=True)
    torch.manual_seed(0)
    critic = risk_learning.build_risk_critic(args["risk"], args["policy"], env, "cpu")
    observation_size = env.single_observation_space.shape[0]
    learner = risk_learning.RiskLearner(
        args["risk"],
        args["train"],
        critic,
        segment_count,
        rollout_steps,
        segment_count,
        (observation_size,),
        torch.float32,
        minibatch_segments * HISTORY_STEPS * rollout_steps,
        0.1,
        contextlib.nullcontext(),
    )
    observations = torch.zeros(segment_count, rollout_steps, observation_size)
    actions = torch.zeros(segment_count, rollout_steps, dtype=torch.long)
    terminals = torch.zeros(segment_count, rollout_steps, dtype=torch.bool)
    masks = torch.ones(segment_count, rollout_steps, dtype=torch.bool)
    _, stats = learner.update(observations, actions, terminals, masks)
    assert stats["risk_critic_updates"] == expected_updates
