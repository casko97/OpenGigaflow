import torch

from opengigaflow.rl import SafetyRolloutFIFO


def _rollout(row_offset, returns):
    count = len(returns)
    observations = torch.arange(row_offset, row_offset + count, dtype=torch.float32).reshape(1, count, 1)
    return observations, torch.tensor([returns], dtype=torch.float32), torch.ones((1, count), dtype=torch.bool)


def test_fifo_evicts_old_rollouts_and_samples_requested_positive_rows():
    fifo = SafetyRolloutFIFO(rollout_capacity=2)
    fifo.append(*_rollout(0, [0.0, 1.0]))
    fifo.append(*_rollout(10, [0.0, 0.0]))
    fifo.append(*_rollout(20, [1.0, 0.0]))

    assert fifo.rollout_count == 2
    assert fifo.row_count == 4
    assert fifo.positive_row_count == 1

    observations, returns, positive_count = fifo.sample(batch_size=8, positive_fraction=0.5, device="cpu")

    assert observations.shape == (8, 1)
    assert returns.shape == (8,)
    assert positive_count == 4
    assert (returns > 0.0).sum() >= 4
    assert torch.all(observations >= 10.0)


def test_fifo_falls_back_to_uniform_sampling_without_positive_rows():
    fifo = SafetyRolloutFIFO(rollout_capacity=8)
    fifo.append(*_rollout(0, [0.0, 0.0]))

    _, returns, positive_count = fifo.sample(batch_size=6, positive_fraction=0.5, device="cpu")

    assert positive_count == 0
    torch.testing.assert_close(returns, torch.zeros(6))


def test_fifo_rollouts_are_torch_save_compatible_for_trainer_resume(tmp_path):
    fifo = SafetyRolloutFIFO(rollout_capacity=8)
    fifo.append(*_rollout(0, [0.0, 1.0]))
    state_path = tmp_path / "safety_fifo.pt"
    torch.save(list(fifo.rollouts), state_path)

    restored = SafetyRolloutFIFO(rollout_capacity=8)
    restored.rollouts.extend(torch.load(state_path, weights_only=False))

    assert restored.rollout_count == 1
    assert restored.row_count == 2
    assert restored.positive_row_count == 1
