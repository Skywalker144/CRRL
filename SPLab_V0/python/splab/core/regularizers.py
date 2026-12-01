"""Game-independent exploration losses. Game priors are gated by the adapter."""

import torch
from torch import Tensor


def entropy_floor(entropy: tuple[Tensor, ...], alpha: float) -> Tensor:
    return -alpha * sum(h.mean() for h in entropy)


def entropy_barrier(entropy: tuple[Tensor, ...], shares: tuple[Tensor, ...],
                    targets: tuple[float, ...], alpha: float) -> Tensor:
    result = entropy[0].new_zeros(())
    for weighted_entropy, share, target in zip(entropy, shares, targets, strict=True):
        mass = share.mean().detach()
        # Normalize by branch occupancy while holding that normalizer fixed.
        conditional = weighted_entropy.mean() / mass.clamp_min(1e-12)
        result = result + alpha * mass * torch.relu(target - conditional).square()
    return result
