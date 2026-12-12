"""Game-independent exploration losses. Game priors are gated by the adapter."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .action_space import ActionTree, chosen


def cap_wait_penalty(log_wait: Tensor, exposure: Tensor, cost_per_second: float) -> Tensor:
    # 0.25 is the fixed win-probability scale used to express the cost in policy units.
    return (cost_per_second / 0.25) * exposure * log_wait.exp()


def cap_wait_log_play_penalty(tree: ActionTree, exposure: Tensor, cost_per_second: float) -> Tensor:
    """Penalize the marginal play probability once the cap timer has elapsed."""
    legal = tree.legal[..., 1:]
    paid = legal.any(dim=-1) & (exposure > 0)
    play = tree.cmd[..., 1:].masked_fill(~legal, -torch.inf)
    # Empty rows need finite inputs to logsumexp even when their output is masked.
    log_play = play.masked_fill(~paid[..., None], 0).logsumexp(dim=-1).masked_fill(~paid, 0)
    return -(cost_per_second / 0.25) * exposure * log_play


def counterfactual_regret(tree: ActionTree, q: Tensor, beta: float, *, mask: Tensor | None = None) -> Tensor:
    """Positive all-command regret on [learner decisions, commands]."""
    logs = tree.cmd.masked_fill(~tree.legal, 0)
    with torch.no_grad():
        advantage = q - (tree.cmd.exp() * q).sum(-1, keepdim=True)
        centered = logs - logs.sum(-1, keepdim=True) / tree.legal.sum(-1, keepdim=True)
        regret = advantage.clamp_min(0).masked_fill(~tree.legal | (centered >= beta), 0)
    loss = -(regret * logs).sum(-1)
    return loss.mean() if mask is None else (loss * mask).sum() / mask.sum().clamp_min(1)


def command_value_loss(q: Tensor, legal: Tensor, command: Tensor, target: Tensor, value: Tensor,
                       *, importance: Tensor | None = None) -> Tensor:
    """Fit the observed command and shrink unsupported alternatives toward the state value."""
    observed = F.smooth_l1_loss(chosen(q, command), target.detach(), beta=0.1, reduction="none")
    if importance is not None:
        observed = observed * importance.detach()
    other = legal.scatter(-1, command[:, None], False)
    anchoring = ((q - value.detach()[:, None]).square() * other).sum(-1) / other.sum(-1).clamp_min(1)
    return observed.mean() + 0.05 * anchoring.mean()


def _mean(value: Tensor, mask: Tensor | None) -> Tensor:
    return value.mean() if mask is None else (value * mask).sum() / mask.sum().clamp_min(1)


def entropy_floor(entropy: tuple[Tensor, ...], alpha: float, *, mask: Tensor | None = None) -> Tensor:
    return -alpha * sum(_mean(h, mask) for h in entropy)


def entropy_barrier(entropy: tuple[Tensor, ...], shares: tuple[Tensor, ...],
                    targets: tuple[float, ...], alpha: float, *, mask: Tensor | None = None) -> Tensor:
    result = entropy[0].new_zeros(())
    for weighted_entropy, share, target in zip(entropy, shares, targets, strict=True):
        mass = _mean(share, mask).detach()
        # Normalize by branch occupancy while holding that normalizer fixed.
        conditional = _mean(weighted_entropy, mask) / mass.clamp_min(1e-12)
        result = result + alpha * mass * torch.relu(target - conditional).square()
    return result
