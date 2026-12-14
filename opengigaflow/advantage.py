import torch
from torch.utils.cpp_extension import CUDA_HOME, ROCM_HOME

try:
    from opengigaflow import _C  # noqa: F401
except ImportError:
    raise ImportError(
        "Failed to import C/CUDA advantage kernel. If you have non-default PyTorch, try installing with --no-build-isolation"
    )

# assumes the op was built with its CUDA kernel whenever torch finds a CUDA / HIP toolkit at import (as setup.py does)
ADVANTAGE_CUDA = bool(CUDA_HOME or ROCM_HOME)


def compute_puff_advantage(values, rewards, terminals, gamma, gae_lambda):
    """GAE advantages; CPU fallback when torch finds no CUDA / HIP toolkit at import (ADVANTAGE_CUDA false)."""
    device = values.device
    if not ADVANTAGE_CUDA:
        values = values.cpu()
        rewards = rewards.cpu()
        terminals = terminals.cpu()
    advantages = torch.zeros_like(values)
    torch.ops.opengigaflow.compute_puff_advantage(values, rewards, terminals, advantages, gamma, gae_lambda)
    return advantages.to(device)
