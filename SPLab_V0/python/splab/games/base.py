"""The common simulator and policy contracts.

Simulator rows are interleaved [game0 seat0, game0 seat1, ...]. Terminal scores
are seat-zero W/D/L scores in [0, 1]. Recurrent policies process time-major
inputs and episode-relative prefixes. Stateless policies process row batches.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Protocol, Sequence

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


class RolloutFrames(tuple):
    """Immutable time sequence. Build time/seat columns once for random minibatch reads."""

    @cached_property
    def columns(self):
        def pack(side):
            result = {}
            for key in getattr(self[0], side):
                values = [getattr(frame, side)[key] for frame in self]
                first = values[0].shape
                result[key] = (np.stack(values) if all(v.shape == first for v in values)
                               else values)
            return result
        return pack("public"), pack("private")


def frame_rows(frames, times, seats, device, *, padded=None):
    """Gather in minibatch order and pad ragged fields to the selected frames' maximum."""
    if not isinstance(frames, RolloutFrames):
        frames = RolloutFrames(frames)
    groups = None

    def gather(key, column):
        nonlocal groups
        if isinstance(column, np.ndarray):
            return torch.as_tensor(column[times, seats], device=device)
        if padded is None or key != padded[0]:
            raise ValueError(f"Inconsistent rollout shapes for fixed-width field {key}")
        axis = padded[1]
        if groups is None:
            flat_times, flat_seats = times.ravel(), seats.ravel()
            order = np.argsort(flat_times, kind="stable")
            starts = np.flatnonzero(np.diff(flat_times[order])) + 1
            groups = [(flat_times[part[0]], part, flat_seats[part]) for part in np.split(order, starts)]
        tail = list(column[0].shape[1:])
        tail[axis - 1] = max(column[t].shape[axis] for t, _, _ in groups)
        out = np.zeros((times.size, *tail), dtype=column[0].dtype)
        destination = [slice(None)] * len(tail)
        for t, positions, rows in groups:
            source = column[t]
            destination[axis - 1] = slice(source.shape[axis])
            out[(positions, *destination)] = source[rows]
        return torch.as_tensor(out.reshape(*times.shape, *tail), device=device)

    public, private = frames.columns
    return ({key: gather(key, column) for key, column in public.items()},
            {key: gather(key, column) for key, column in private.items()})


@dataclass
class PolicyOutput:
    actions: Tensor
    logp: Tensor
    value: Tensor
    state: Tensor | None = None
    shape: Tensor | None = None
    behavior_logp: Tensor | None = None


@dataclass
class Prediction:
    policy: ActionTree
    value: Tensor
    state: Tensor | None = None
    aux: tuple[Tensor, ...] = ()
    shape: Tensor | None = None
    command_features: Tensor | None = None


@dataclass
class Transition:
    done: np.ndarray
    score: np.ndarray
    reward: np.ndarray
    metrics: dict | None = None
    terminal: np.ndarray | None = None


@dataclass
class RolloutBatch:
    frames: Sequence[Observation]
    actions: np.ndarray
    logp: np.ndarray | None
    values: np.ndarray
    advantage: np.ndarray | None
    targets: np.ndarray
    done: np.ndarray
    active: np.ndarray
    stats: dict
    shape_targets: np.ndarray | None = None
    behavior_logp: np.ndarray | None = None
    search_targets: dict | None = None
    command_targets: np.ndarray | None = None
    init_hidden: Tensor | None = None
    init_critic: Tensor | None = None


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
    def training_critic(self, model: nn.Module, private: TensorFields, state: Tensor | None,
                        pred: Prediction) -> tuple[Tensor | None, Tensor | None]:
        """Private state-value and all-command logits, aligned with the actor's leading axes."""
        ...
    def session(self, games: int, seed: int, *, training: bool = False) -> Session: ...
    def initial(self, model: nn.Module, rows: int, device: torch.device) -> Tensor | None: ...
    def act(self, model: nn.Module, obs: ArrayFields, state: Tensor | None,
            generator: torch.Generator, temperature: float = 1.0) -> PolicyOutput: ...
    def forward(self, model: nn.Module, obs: TensorFields, state: Tensor | None,
                *, auxiliary: bool = False) -> Prediction: ...
    def rows(self, frames: Sequence[Observation], times: np.ndarray, seats: np.ndarray,
             device: torch.device) -> tuple[TensorFields, TensorFields]: ...
    def idle(self, actions: Tensor) -> Tensor: ...
