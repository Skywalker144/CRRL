"""Frozen references, EMA and staged R-NaD regularization."""

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from ..config import SelfPlay
from ..provenance import cpu_state, load, save
from .action_space import ActionTree, chain_kl, mixture_kl
from .schedules import scale


def frozen_copy(model):
    reference = deepcopy(model).eval().requires_grad_(False)
    # deepcopy clones each recurrent parameter separately, losing cuDNN's shared storage.
    for layer in reference.modules():
        if isinstance(layer, nn.LSTM):
            layer.flatten_parameters()
    return reference


class Magnet:
    def __init__(self, config: SelfPlay, folder: Path, make_model: Callable, *, defer_cleanup=False):
        self.config = config
        self.folder = folder
        self.make_model = make_model
        self.defer_cleanup = defer_cleanup
        self.anchor = None
        self.age = None
        self.history: dict[int, str] = {}
        self.cache = OrderedDict()

    def _prune(self, min_key: int) -> None:
        for stale in [key for key in self.history if key < min_key]:
            file = self.history.pop(stale)
            self.cache.pop(stale, None)
            if not self.defer_cleanup:
                (self.folder / file).unlink(missing_ok=True)

    def begin(self, model: nn.Module, update: int) -> tuple[nn.Module, ...]:
        cfg, mode = self.config, self.config.magnet_mode
        if mode.startswith("window_") or mode == "mix_rev":
            should_save = mode.startswith("window_") or update == 0 or update % cfg.snapshot_every == 0
            if should_save and update not in self.history:
                from uuid import uuid4
                path = self.folder / f"{update:08d}-{uuid4().hex}.pt"
                save(path, cpu_state(model.state_dict()))
                self.history[update] = path.name
            if mode == "mix_rev":
                if update < cfg.magnet_warmup or update == 0 or not self.history:
                    return ()
                stored = sorted(self.history)
                keys = tuple(max((k for k in stored if k <= int(update * fraction)), default=stored[0])
                             for fraction in cfg.mix_fractions)
                self._prune(min(keys))
            else:
                self._prune(max(0, update - cfg.magnet_lag))
                if update < cfg.magnet_warmup:
                    return ()
                key = update - cfg.magnet_lag
                if key < 0:
                    return ()
                keys = (key,)
            next_cache = OrderedDict()
            for key in dict.fromkeys(keys):
                reference = self.cache.get(key)
                if reference is None:
                    reference = self.make_model().eval().requires_grad_(False)
                    reference.load_state_dict(load(self.folder / self.history[key]))
                next_cache[key] = reference
            self.cache = next_cache
            return tuple(self.cache[key] for key in keys)
        if update < cfg.magnet_warmup or mode in {"none", "uniform"}:
            return ()
        if self.anchor is None:
            self.anchor = frozen_copy(model)
            self.age = update
        elif mode == "rnad" and update - self.age >= cfg.stage_updates:
            self.blend(model, cfg.rnad_alpha)
            self.age = update
        return (self.anchor,)

    @torch.no_grad()
    def blend(self, model: nn.Module, tau: float) -> None:
        for reference, parameter in zip(self.anchor.parameters(), model.parameters(), strict=True):
            reference.lerp_(parameter, tau)

    def advance(self, model: nn.Module, interval: str) -> None:
        if (self.anchor is not None and self.config.magnet_mode.startswith("emagnet_")
                and self.config.magnet_ema_interval == interval):
            self.blend(model, self.config.magnet_tau)

    def coefficient(self, update: int, anchor_kl: float = 0.0) -> float:
        cfg = self.config
        if update < cfg.magnet_warmup:
            return 0.0
        alpha = cfg.magnet_alpha * scale(cfg.magnet_schedule, update - cfg.magnet_warmup,
                                         cfg.magnet_decay_updates)
        return alpha / (1 + cfg.magnet_damping * max(anchor_kl, 0))

    def state_dict(self) -> dict:
        return dict(age=self.age, anchor=cpu_state(self.anchor.state_dict()) if self.anchor is not None else None,
                    history=dict(self.history))

    def restore(self, payload: dict) -> None:
        self.age = payload["age"]
        self.history = dict(payload["history"])
        self.cache.clear()
        self.anchor = None
        if payload["anchor"] is not None:
            self.anchor = self.make_model().eval().requires_grad_(False)
            self.anchor.load_state_dict(payload["anchor"])
        for file in self.history.values():
            if not (self.folder / file).is_file():
                raise RuntimeError(f"Missing magnet snapshot {file}")


def loss(cfg: SelfPlay, current: ActionTree, references: tuple[ActionTree, ...], alpha: float,
         *, reverse_kl: tuple[Tensor, ...] | None = None, mask: Tensor | None = None) -> Tensor:
    denom = mask.sum().clamp_min(1) if mask is not None else None

    def mean(value):
        return value.mean() if mask is None else (value * mask).sum() / denom

    mode = cfg.magnet_mode
    if not alpha or mode == "none" or mode == "rnad" and cfg.rnad_mode == "reward_transform":
        return current.cmd.new_zeros(())
    if mode == "uniform":
        divergences = chain_kl(current, current.uniforms())
    elif not references:
        return current.cmd.new_zeros(())
    elif mode == "mix_rev":
        multiplier = cfg.magnet_head_scales[0] if cfg.magnet_head_scales else 1.0
        return alpha * multiplier * mean(mixture_kl(current, references))
    elif mode.endswith("_fwd"):
        divergences = chain_kl(references[0], current)
    else:
        divergences = reverse_kl if reverse_kl is not None else chain_kl(current, references[0])
    return alpha * sum((cfg.magnet_head_scales[i] if i < len(cfg.magnet_head_scales) else 1) * mean(v)
                       for i, v in enumerate(divergences))
