"""Time-major TD(lambda) targets. A done transition belongs to its old episode."""

import numpy as np


def lambda_returns(values: np.ndarray, rewards: np.ndarray, done: np.ndarray, lam: float | np.ndarray,
                   *, gamma: float = 1.0) -> np.ndarray:
    """Dense reward λ-return with a scalar or one λ per transition."""
    per_step = np.ndim(lam) > 0
    if per_step and np.shape(lam) != rewards.shape:
        raise ValueError("Per-transition lambda must match rewards.shape")
    result = np.empty_like(rewards, dtype=np.float32)
    carry = values[-1].copy()
    for t in range(len(rewards) - 1, -1, -1):
        weight = lam[t] if per_step else lam
        carry = rewards[t] + gamma * np.where(done[t], 0.0, (1 - weight) * values[t + 1] + weight * carry)
        result[t] = carry
    return result


def gae(values: np.ndarray, rewards: np.ndarray, done: np.ndarray, lam: float | np.ndarray,
        *, gamma: float = 1.0) -> np.ndarray:
    return lambda_returns(values, rewards, done, lam, gamma=gamma) - values[:-1]


def normalize(advantage: np.ndarray, active: np.ndarray, floor: float = 1e-5) -> np.ndarray:
    selected = advantage[active]
    if not len(selected):
        raise ValueError("No learner decisions in rollout")
    return (advantage - selected.mean()) / max(float(selected.std()), floor)


def policy_estimates(values, rewards, done, choices, *, policy_lam, target_lam, gamma, floor, correction=None):
    if correction is not None:
        # An additive baseline applied after the rho correction would be
        # sampled under the behavior distribution.
        return vtrace_returns(values, rewards, done, lam=target_lam, gamma=gamma, **correction)
    targets = lambda_returns(values, rewards, done, target_lam, gamma=gamma)
    advantage = (targets - values[:-1] if target_lam is policy_lam
                 else gae(values, rewards, done, policy_lam, gamma=gamma))
    return targets, normalize(advantage, choices, floor) if choices.any() else np.zeros_like(advantage)


def command_importance(log_pi, log_mu):
    """Ratio for the actions marginalized out of Q(s, own command)."""
    log_ratio = np.asarray(log_pi, dtype=np.float64) - log_mu
    other = np.arange(log_ratio.shape[-2]) ^ 1
    return np.exp(log_ratio[..., 1:].sum(-1) + log_ratio.sum(-1)[..., other])


def vtrace_returns(values, rewards, done, log_pi, log_mu, lam=1.0, *,
                   gamma=1.0, rho_bar=1.0, c_bar=1.0):
    """Time-major V-trace(λ) targets and ρ-weighted policy advantages.

    values includes the final bootstrap row. Log probabilities describe the
    sampled transition under each policy, including all active action heads.
    """
    log_ratio = np.asarray(log_pi, dtype=np.float64) - log_mu
    rho = np.exp(np.minimum(log_ratio, np.log(rho_bar)))
    c = lam * np.exp(np.minimum(log_ratio, np.log(c_bar)))
    targets = np.empty_like(rewards, dtype=np.float32)
    advantages = np.empty_like(targets)
    next_target = values[-1]
    for t in reversed(range(len(rewards))):
        discount = gamma * np.logical_not(done[t])
        delta = rewards[t] + discount * values[t + 1] - values[t]
        advantages[t] = rho[t] * (rewards[t] + discount * next_target - values[t])
        next_target = values[t] + rho[t] * delta + discount * c[t] * (next_target - values[t + 1])
        targets[t] = next_target
    return targets, advantages
