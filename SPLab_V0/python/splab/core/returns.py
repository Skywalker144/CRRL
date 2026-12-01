"""Time-major TD(lambda) targets. A done transition belongs to its old episode."""

import numpy as np


def lambda_returns(values: np.ndarray, rewards: np.ndarray, done: np.ndarray, lam: float,
                   *, gamma: float = 1.0) -> np.ndarray:
    """Dense reward λ-return; terminal values are never bootstrapped."""
    result = np.empty_like(rewards, dtype=np.float32)
    carry = values[-1].copy()
    for t in range(len(rewards) - 1, -1, -1):
        carry = rewards[t] + gamma * np.where(done[t], 0.0, (1 - lam) * values[t + 1] + lam * carry)
        result[t] = carry
    return result


def gae(values: np.ndarray, rewards: np.ndarray, done: np.ndarray, lam: float,
        *, gamma: float = 1.0) -> np.ndarray:
    return lambda_returns(values, rewards, done, lam, gamma=gamma) - values[:-1]


def normalize(advantage: np.ndarray, active: np.ndarray, floor: float = 1e-5) -> np.ndarray:
    selected = advantage[active]
    if not len(selected):
        raise ValueError("No learner decisions in rollout")
    return (advantage - selected.mean()) / max(float(selected.std()), floor)
