"""CR row batches with interleaved seats and seat-zero terminal scores."""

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


def entity_width(entities, index):
    """Trim padding by the explicit presence bit, including anonymous entities."""
    used = np.flatnonzero(entities[index[0], index[1], :, -1].any(axis=0))
    buckets = int(used[-1]) // 8 + 1 if len(used) else 1
    return min(entities.shape[2], buckets * 8)


def gather_rows(key, column, index, width):
    if width is not None and key in ("ent", "timers"):
        return column[index[0], index[1], :width]
    return column[index]


@dataclass
class Observation:
    public: ArrayFields
    private: ArrayFields
    privileged: ArrayFields | None = None
    at_cap: np.ndarray | None = None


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

    @cached_property
    def value_columns(self):
        return {key: np.stack([frame.privileged[key] for frame in self])
                for key in self[0].privileged}

    def value_rows(self, index, device, *, compact=False):
        public = self.columns[0]
        private = self.value_columns
        private_width = entity_width(private["ent"], index) if compact else None
        public_width = entity_width(public["ent"], index) if compact else None
        return ({key: to_device(gather_rows(key, column, index, private_width), device)
                 for key, column in private.items()},
                {key: to_device(gather_rows(key, public[key], index, public_width), device)
                 for key in ("ent", "timers", "scalars")})


def frame_rows(frames, times, seats, device, *, padded=None, prepare_field=None, compact=False):
    """Gather in minibatch order and pad ragged fields to the selected frames' maximum."""
    if not isinstance(frames, RolloutFrames):
        frames = RolloutFrames(frames)
    public, private = frames.columns
    batch = times, seats
    width = entity_width(public["ent"], batch) if compact else None

    def gather(key, column):
        if isinstance(column, np.ndarray):
            array = gather_rows(key, column, batch, width)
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

    return ({key: gather(key, column) for key, column in public.items()},
            {key: gather(key, column) for key, column in private.items()})


@dataclass
class PolicyOutput:
    actions: Tensor
    logp: Tensor
    value: Tensor | None
    shape: Tensor | None = None
    behavior_logp: Tensor | None = None
    frame_state: Tensor | None = None


@dataclass
class Prediction:
    policy: ActionTree
    value: Tensor | None
    aux: tuple[Tensor, ...] = ()
    shape: Tensor | None = None
    command_features: Tensor | None = None
    frame_state: Tensor | None = None


@dataclass
class Transition:
    done: np.ndarray
    score: np.ndarray
    reward: np.ndarray
    cap_wait_exposure: np.ndarray | None = None


@dataclass
class RolloutBatch:
    frames: Sequence[Observation]
    actions: np.ndarray
    logp: np.ndarray
    values: np.ndarray
    advantage: np.ndarray
    targets: np.ndarray
    done: np.ndarray
    active: np.ndarray
    stats: dict
    shape_targets: np.ndarray | None = None
    behavior_logp: np.ndarray | None = None
    command_targets: np.ndarray | None = None
    selectable: np.ndarray | None = None
    cap_wait_exposure: np.ndarray | None = None
    scores: np.ndarray | None = None
    margin_targets: np.ndarray | None = None
    frame_boundaries: dict[int, Tensor] | None = None
    command_importance: np.ndarray | None = None


@dataclass(frozen=True)
class MetricRatio:
    numerator: Tensor
    support: Tensor


@dataclass(frozen=True)
class MatchResult:
    wins: int
    draws: int
    losses: int
    matchup_results: dict[str, dict[str, int]] | None = None

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games

    def as_dict(self) -> dict:
        result = dict(wins=self.wins, draws=self.draws, losses=self.losses)
        if self.matchup_results is not None:
            result["matchup_results"] = self.matchup_results
        return result

    def reversed(self) -> "MatchResult":
        results = self.matchup_results
        if results is not None:
            results = {"/".join(key.split("/")[::-1]): dict(wins=row["losses"], draws=row["draws"], losses=row["wins"])
                       for key, row in results.items()}
        return MatchResult(self.losses, self.draws, self.wins, results)


class Session(Protocol):
    def observe(self, *, training: bool = False, defer_targets: bool = False) -> Observation: ...
    def record_targets(self, frame: Observation) -> None: ...
    def step(self, actions: np.ndarray) -> Transition: ...
    def bot(self, name: str, obs: ArrayFields, seats: np.ndarray) -> np.ndarray: ...
    def close(self) -> None: ...


class GameAdapter(Protocol):
    device: torch.device
    head_names: tuple[str, ...]
    bots: tuple[str, ...]
    max_steps: int

    def identity(self) -> dict: ...
    def model_identity(self) -> dict: ...
    def model(self) -> nn.Module: ...
    def critic(self) -> nn.Module | None: ...
    def training_critic(self, model: nn.Module, private: TensorFields, pred: Prediction) -> Tensor: ...
    def training_session(self, games: int, seed: int, *, shaping: bool) -> Session: ...
    def act(self, model: nn.Module, obs: ArrayFields, generator: torch.Generator,
            temperature: float = 1.0) -> PolicyOutput: ...
    def forward(self, model: nn.Module, obs: TensorFields, *, auxiliary: bool = False,
                with_command_features: bool = False) -> Prediction: ...
    def rows(self, frames: Sequence[Observation], times: np.ndarray, seats: np.ndarray,
             device: torch.device) -> tuple[TensorFields, TensorFields]: ...
    def idle(self, actions: Tensor) -> Tensor: ...
