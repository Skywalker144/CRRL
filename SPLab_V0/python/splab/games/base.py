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


def to_device(array, device):
    """Queue a host input on the consuming stream without a fence between fields."""
    return torch.as_tensor(array).to(device, non_blocking=True)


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

    @cached_property
    def padded_columns(self):
        return {}

    def padded_column(self, key, column, axis):
        cache_key = (key, id(column), axis)
        if cache_key not in self.padded_columns:
            widths = np.array([v.shape[axis] for v in column], dtype=np.intp)
            shape = list(column[0].shape)
            shape[axis] = int(widths.max())
            values = np.zeros((len(column), *shape), dtype=column[0].dtype)
            index = [slice(None)] * len(shape)
            for dst, src, width in zip(values, column, widths, strict=True):
                index[axis] = slice(width)
                dst[tuple(index)] = src
            self.padded_columns[cache_key] = values, widths
        return self.padded_columns[cache_key]


def frame_rows(frames, times, seats, device, *, padded=None, prepare_field=None):
    """Gather in minibatch order and pad ragged fields to the selected frames' maximum."""
    if not isinstance(frames, RolloutFrames):
        frames = RolloutFrames(frames)
    def gather(key, column):
        if isinstance(column, np.ndarray):
            array = column[times, seats]
            if prepare_field is not None and key == prepare_field[0]:
                array = prepare_field[1](array)
            return to_device(array, device)
        if padded is None or key != padded[0]:
            raise ValueError(f"Inconsistent rollout shapes for fixed-width field {key}")
        axis = padded[1]
        values, widths = frames.padded_column(key, column, axis)
        index = [times, seats, *([slice(None)] * (values.ndim - 2))]
        index[axis + 1] = slice(int(widths[times].max()))
        return to_device(values[tuple(index)], device)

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
    selectable: np.ndarray | None = None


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
