import contextlib

import pytest
import torch

from opengigaflow.rl import SafetyCriticUpdater


class PerActionCostCritic(torch.nn.Module):
    def __init__(self, action_count):
        super().__init__()
        self.linear = torch.nn.Linear(1, action_count)

    def forward(self, observations):
        return self.linear(observations)


def _updater(critic, seed=3):
    return SafetyCriticUpdater(
        critic,
        torch.optim.SGD(critic.parameters(), lr=0.5),
        minibatch_size=2,
        update_epochs=2,
        max_grad_norm=1.0,
        generator=torch.Generator().manual_seed(seed),
        amp_context=contextlib.nullcontext(),
    )


def _rollout():
    observations = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
    actions = torch.tensor([[0, 1, 1, 0]], dtype=torch.int32)
    returns = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    labels = torch.tensor([[False, True, False, False]])
    masks = torch.tensor([[True, True, True, False]])
    return observations, actions, returns, labels, masks


def test_updater_trains_only_the_taken_action_on_valid_rows():
    torch.manual_seed(0)
    critic = PerActionCostCritic(action_count=3)
    task_critic = torch.nn.Linear(1, 1)
    task_weight_before = task_critic.weight.detach().clone()
    untaken_weight_before = critic.linear.weight[2].detach().clone()

    stats = _updater(critic).update(*_rollout())

    assert stats["safety_critic_valid_rows"] == 3
    assert stats["safety_critic_updates"] == 4
    assert stats["safety_critic_positive_rows"] == 1
    assert stats["safety_critic_positive_fraction"] == 1 / 3
    assert stats["safety_critic_action_coverage"] == pytest.approx(2 / 3)
    assert stats["safety_critic_positive_action_coverage"] == pytest.approx(1 / 3)
    assert stats["safety_critic_min_action_rows"] == 0
    assert torch.isfinite(torch.tensor(stats["safety_critic_loss"]))
    torch.testing.assert_close(critic.linear.weight[2], untaken_weight_before)
    torch.testing.assert_close(task_critic.weight, task_weight_before)


def test_updater_shuffles_from_its_own_generator_without_touching_the_global_stream():
    torch.manual_seed(0)
    first_critic = PerActionCostCritic(action_count=3)
    second_critic = PerActionCostCritic(action_count=3)
    second_critic.load_state_dict(first_critic.state_dict())

    torch.manual_seed(42)
    _updater(first_critic).update(*_rollout())
    after_update = torch.rand(1)
    torch.manual_seed(42)
    _updater(second_critic).update(*_rollout())

    torch.manual_seed(42)
    assert torch.equal(after_update, torch.rand(1))
    torch.testing.assert_close(first_critic.linear.weight, second_critic.linear.weight)


def test_updater_skips_rollouts_without_valid_rows():
    critic = PerActionCostCritic(action_count=2)
    observations, actions, returns, labels, _ = _rollout()

    stats = _updater(critic).update(observations, actions, returns, labels, torch.zeros((1, 4), dtype=torch.bool))

    assert stats == {"safety_critic_updates": 0, "safety_critic_valid_rows": 0}
