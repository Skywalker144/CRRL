"""Scheduling functions indexed by completed updates."""

from dataclasses import dataclass
import math


def scale(mode: str, update: int, decay: int, *, hold: int = 0, floor: float = 0.0) -> float:
    if mode == "constant":
        return 1.0
    if mode == "power_law":
        factor = (1 + update / decay) ** -0.5
    elif mode in {"cosine", "piecewise_hold_cosine"}:
        progress = min(max(0, update - (hold if mode == "piecewise_hold_cosine" else 0)) / decay, 1)
        factor = 0.5 * (1 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unknown schedule {mode!r}")
    return floor + (1 - floor) * factor


@dataclass
class KLAdaptiveLR:
    target: float
    factor: float = 1.0

    def observe(self, kl: float) -> None:
        if not self.target:
            return
        if kl > 1.5 * self.target:
            self.factor = max(0.05, self.factor / 1.5)
        elif kl < self.target / 1.5:
            self.factor = min(2.0, self.factor * 1.5)
