import torch

from opengigaflow.rl import SafetyCriticUpdater, SafetyRolloutFIFO


def test_updater_changes_only_the_standalone_safety_critic():
    safety_critic = torch.nn.Linear(1, 1, bias=False)
    task_critic = torch.nn.Linear(1, 1, bias=False)
    task_weight_before = task_critic.weight.detach().clone()
    optimizer = torch.optim.SGD(safety_critic.parameters(), lr=0.1)
    updater = SafetyCriticUpdater(
        safety_critic,
        optimizer,
        SafetyRolloutFIFO(rollout_capacity=8),
        minibatch_size=2,
        update_epochs=2,
        positive_fraction=0.5,
        max_grad_norm=1.0,
    )
    observations = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
    returns = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    masks = torch.ones((1, 4), dtype=torch.bool)
    safety_weight_before = safety_critic.weight.detach().clone()

    stats = updater.update(observations, returns, masks)

    assert stats["safety_critic_updates"] == 4
    assert stats["safety_critic_fifo_rows"] == 4
    assert stats["safety_critic_positive_rows"] == 1
    assert stats["safety_critic_positive_fraction"] == 0.5
    assert torch.isfinite(torch.tensor(stats["safety_critic_explained_variance"]))
    assert not torch.equal(safety_critic.weight, safety_weight_before)
    torch.testing.assert_close(task_critic.weight, task_weight_before)


def test_updater_skips_empty_rollouts():
    safety_critic = torch.nn.Linear(1, 1)
    updater = SafetyCriticUpdater(
        safety_critic,
        torch.optim.SGD(safety_critic.parameters(), lr=0.1),
        SafetyRolloutFIFO(rollout_capacity=8),
        minibatch_size=2,
        update_epochs=2,
        positive_fraction=0.5,
        max_grad_norm=1.0,
    )

    stats = updater.update(torch.zeros((1, 2, 1)), torch.zeros((1, 2)), torch.zeros((1, 2), dtype=torch.bool))

    assert stats == {"safety_critic_updates": 0, "safety_critic_fifo_rows": 0}
