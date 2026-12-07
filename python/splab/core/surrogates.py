"""Per-sample policy objectives and importance clipping statistics."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ..config import SelfPlay
from .action_space import ActionTree


@dataclass(frozen=True)
class Surrogate:
    loss: Tensor
    clipped: Tensor


def adaptive_epsilon(old_logp: Tensor, delta: float, maximum: float) -> Tensor:
    return (delta / old_logp.detach().exp().clamp_min(1e-8)).sqrt().clamp_max(maximum)


def clipped_objective(logp: Tensor, old_logp: Tensor, advantage: Tensor, epsilon) -> Surrogate:
    log_ratio = logp - old_logp.detach()
    if isinstance(epsilon, Tensor):
        lower = torch.log1p(-epsilon.clamp_max(1))
        upper = torch.log1p(epsilon)
    else:
        lower = math.log1p(-epsilon) if epsilon < 1 else -math.inf
        upper = math.log1p(epsilon)
    clipped = (log_ratio < lower) | (log_ratio > upper)
    # Select the effective ratio before exponentiating. A clipped positive
    # advantage can have a finite loss even when the unclipped ratio overflows.
    effective = torch.where(advantage > 0, log_ratio.clamp_max(upper), log_ratio.clamp_min(lower))
    nonzero = advantage != 0
    magnitude = advantage.abs().masked_fill(~nonzero, 1).log()
    loss = -advantage.sign() * (effective.masked_fill(~nonzero, 0) + magnitude).exp()
    return Surrogate(loss, clipped)


def objective(config: SelfPlay, tree: ActionTree, action: Tensor, old: Tensor, advantage: Tensor) -> Surrogate:
    terms, active = tree.selected(action)
    advantage = advantage.detach()
    if config.surrogate == "ripo_factored":
        epsilon = adaptive_epsilon(old, config.ripo_delta, config.ripo_epsilon_max)
        result = clipped_objective(terms, old, advantage[..., None], epsilon)
        return Surrogate((result.loss * active).sum(-1), (result.clipped & active).any(-1))
    logp, old_logp = terms.sum(-1), old.sum(-1).detach()
    if config.surrogate == "neurd":
        centered, _ = tree.selected(action, centered=True)
        beta = config.beta_neurd
        gated = ((centered >= beta) & (advantage[..., None] > 0) |
                 (centered <= -beta) & (advantage[..., None] < 0)) & active
        ratio = (logp.detach() - old_logp).exp()
        corrected = ratio.clamp_max(config.neurd_ratio_cap) * advantage
        return Surrogate(-(terms.masked_fill(gated, 0).sum(-1) * corrected),
                         gated.any(-1) | (ratio > config.neurd_ratio_cap))
    epsilon = config.ppo_epsilon if config.surrogate == "ppo" else adaptive_epsilon(
        old_logp, config.ripo_delta, config.ripo_epsilon_max)
    return clipped_objective(logp, old_logp, advantage, epsilon)
