"""Per-sample policy objectives and importance clipping statistics."""

from dataclasses import dataclass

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
    ratio = (logp - old_logp.detach()).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    loss = -torch.minimum(ratio * advantage, clipped * advantage)
    return Surrogate(loss, ratio != clipped)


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
