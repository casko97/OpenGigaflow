import torch

from opengigaflow.rl import SafetyCriticUpdater, SafetyRolloutFIFO


def test_updater_changes_only_the_standalone_safety_critic():
    safety_critic = torch.nn.Linear(1, 2, bias=False)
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
    actions = torch.tensor([[0, 1, 0, 1]])
    returns = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    active_hazards = torch.tensor([[False, True, False, True]])
    masks = torch.ones((1, 4), dtype=torch.bool)
    safety_weight_before = safety_critic.weight.detach().clone()

    stats = updater.update(observations, actions, returns, active_hazards, masks)

    assert stats["safety_critic_updates"] == 4
    assert stats["safety_critic_fifo_rows"] == 4
    assert stats["safety_critic_positive_rows"] == 1
    assert stats["safety_critic_positive_fraction"] == 0.5
    assert stats["safety_critic_action_coverage"] == 1.0
    assert stats["safety_critic_positive_action_coverage"] == 0.5
    assert stats["safety_critic_min_action_rows"] == 2
    assert stats["safety_critic_min_positive_action_rows"] == 0
    assert torch.isfinite(torch.tensor(stats["safety_critic_explained_variance"]))
    assert not torch.equal(safety_critic.weight, safety_weight_before)
    torch.testing.assert_close(task_critic.weight, task_weight_before)


def test_updater_regresses_only_the_executed_action_value():
    safety_critic = torch.nn.Linear(1, 2, bias=False)
    safety_critic.weight.data.zero_()
    updater = SafetyCriticUpdater(
        safety_critic,
        torch.optim.SGD(safety_critic.parameters(), lr=0.1),
        SafetyRolloutFIFO(rollout_capacity=8),
        minibatch_size=2,
        update_epochs=1,
        positive_fraction=0.0,
        max_grad_norm=1.0,
    )
    observations = torch.tensor([[[1.0], [2.0]]])
    actions = torch.tensor([[0, 0]])
    returns = torch.tensor([[1.0, 1.0]])
    active_hazards = torch.tensor([[True, True]])
    masks = torch.ones((1, 2), dtype=torch.bool)

    updater.update(observations, actions, returns, active_hazards, masks)

    assert safety_critic.weight[0].item() != 0.0
    assert safety_critic.weight[1].item() == 0.0


def test_fifo_reports_action_and_positive_action_support():
    fifo = SafetyRolloutFIFO(rollout_capacity=8)
    fifo.append(
        torch.zeros((1, 4, 1)),
        torch.tensor([[0, 1, 1, 2]]),
        torch.zeros((1, 4)),
        torch.tensor([[False, True, True, False]]),
        torch.ones((1, 4), dtype=torch.bool),
    )

    action_rows, positive_action_rows = fifo.action_support(action_count=4)

    assert action_rows.tolist() == [1, 2, 1, 0]
    assert positive_action_rows.tolist() == [0, 2, 0, 0]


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

    stats = updater.update(
        torch.zeros((1, 2, 1)),
        torch.zeros((1, 2), dtype=torch.long),
        torch.zeros((1, 2)),
        torch.zeros((1, 2), dtype=torch.bool),
        torch.zeros((1, 2), dtype=torch.bool),
    )

    assert stats == {"safety_critic_updates": 0, "safety_critic_fifo_rows": 0}
