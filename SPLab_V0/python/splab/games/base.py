"""The common simulator and policy contracts.

Simulator rows are interleaved [game0 seat0, game0 seat1, ...]. Terminal scores
are seat-zero W/D/L scores in [0, 1]. Recurrent policies process time-major
inputs and episode-relative prefixes. Stateless policies process row batches.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import Tensor, nn

from ..core.action_space import ActionTree

ArrayFields = dict[str, np.ndarray]
TensorFields = dict[str, Tensor]


@dataclass
class Observation:
    public: ArrayFields
    private: ArrayFields


@dataclass
class PolicyOutput:
    actions: Tensor
    logp: Tensor
    value: Tensor
    state: Tensor | None = None
    shape: Tensor | None = None


@dataclass
class Prediction:
    policy: ActionTree
    value: Tensor
    state: Tensor | None = None
    aux: tuple[Tensor, ...] = ()
    shape: Tensor | None = None


@dataclass
class Transition:
    done: np.ndarray
    score: np.ndarray
    reward: np.ndarray
    metrics: dict | None = None


@dataclass
class RolloutBatch:
    frames: list[Observation]
    actions: np.ndarray
    logp: np.ndarray
    values: np.ndarray
    advantage: np.ndarray
    targets: np.ndarray
    done: np.ndarray
    active: np.ndarray
    stats: dict
    shape_targets: np.ndarray | None = None


@dataclass(frozen=True)
class MatchResult:
    wins: int
    draws: int
    losses: int

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games

    def __add__(self, other: "MatchResult") -> "MatchResult":
        return MatchResult(self.wins + other.wins, self.draws + other.draws, self.losses + other.losses)

    def reversed(self) -> "MatchResult":
        return MatchResult(self.losses, self.draws, self.wins)


class Session(Protocol):
    def observe(self, *, training: bool = False) -> Observation: ...
    def step(self, actions: np.ndarray) -> Transition: ...
    def bot(self, name: str, obs: ArrayFields, seats: np.ndarray) -> np.ndarray: ...
    def close(self) -> None: ...


class GameAdapter(Protocol):
    device: torch.device
    recurrent: bool
    fixed_episode_batch: bool
    head_names: tuple[str, ...]
    bots: tuple[str, ...]
    max_steps: int

    def identity(self) -> dict: ...
    def model(self) -> nn.Module: ...
    def critic(self) -> nn.Module | None: ...
    def session(self, games: int, seed: int, *, training: bool = False) -> Session: ...
    def initial(self, model: nn.Module, rows: int, device: torch.device) -> Tensor | None: ...
    def act(self, model: nn.Module, obs: ArrayFields, state: Tensor | None,
            generator: torch.Generator, temperature: float = 1.0) -> PolicyOutput: ...
    def forward(self, model: nn.Module, obs: TensorFields, state: Tensor | None,
                *, auxiliary: bool = False) -> Prediction: ...
    def rows(self, frames: list[Observation], times: np.ndarray, seats: np.ndarray,
             device: torch.device) -> tuple[TensorFields, TensorFields]: ...
    def idle(self, actions: Tensor) -> Tensor: ...
