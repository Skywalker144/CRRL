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
    target: float = 0.0
    factor: float = 1.0
    low: float = 0.0
    high: float = 0.0
    up: float = 1.03
    down: float = 0.95
    min_scale: float = 0.15
    max_scale: float = 1.2

    def observe(self, kl: float, *, allow_up: bool = True, early_stopped: bool = False) -> None:
        if self.high > 0 or self.low > 0:
            if early_stopped or (self.high > 0 and kl > self.high):
                self.factor = max(self.min_scale, self.factor * self.down)
            elif allow_up and self.low > 0 and kl < self.low:
                self.factor = min(self.max_scale, self.factor * self.up)
            return
        if not self.target:
            return
        if early_stopped or kl > 1.5 * self.target:
            self.factor = max(0.05, self.factor / 1.5)
        elif allow_up and kl < self.target / 1.5:
            self.factor = min(2.0, self.factor * 1.5)
