"""Truncated backpropagation over complete CR rollout episodes."""

import numpy as np
import torch

from .frozen_cache import FrozenPolicyCache
from ..games.base import to_device
from ..games.cr.adapter import initial_frame_state


def is_boundary(tick, length, burn_in=0):
    return tick % length == 0 or (tick + burn_in) % length == 0


class EpisodeChunks:
    """One episode per physical seat in a CR rollout, with padded tails."""

    def __init__(self, active, length, burn_in=0):
        self.length = length
        self.burn_in = burn_in
        self.ends = active.sum(0)
        if not np.array_equal(active, np.arange(len(active))[:, None] < self.ends):
            raise ValueError("Recurrent rollout requires one contiguous learner episode per seat")
        self.starts, self.seats = np.nonzero(active[::length])
        self.starts *= length

    def batches(self, rng, minibatch):
        permutation = rng.permutation(len(self.starts))
        count = minibatch // self.length
        for offset in range(0, len(permutation), count):
            yield permutation[offset:offset + count]

    def indices(self, ids, *, burn=False):
        start, seats = self.starts[ids], self.seats[ids]
        length = self.burn_in if burn else self.length
        t = start[None] + np.arange(length)[:, None] - (length if burn else 0)
        valid = (t >= 0) & (t < self.ends[seats])
        return t.clip(0, self.ends[seats] - 1), np.broadcast_to(seats, t.shape), valid

    def state(self, boundaries, ids, *, burn=False):
        starts = self.starts[ids]
        if burn:
            starts = (starts - self.burn_in).clip(min=0)
        return torch.stack([boundaries[t][seat] for t, seat in zip(starts, self.seats[ids], strict=True)])


@torch.no_grad()
def replay_frames(adapter, models, rollout, length, *, cache=None, burn_in=0):
    """Reconstruct each policy's history once and record its chunk boundaries."""
    active = rollout.active
    states = [initial_frame_state(model, active.shape[1], adapter.device) for model in models]
    boundaries = [{} for _ in models]
    for t, frame in enumerate(rollout.frames):
        seats = np.flatnonzero(active[t])
        if not len(seats):
            break
        if is_boundary(t, length, burn_in):
            for stored, state in zip(boundaries, states, strict=True):
                stored[t] = state.clone()
        save_policy = cache is not None and cache.filling
        trees = []
        for model, state in zip(models, states, strict=True):
            result = adapter.replay_frame(model, frame.public, seats, state[seats], policy=save_policy)
            if save_policy:
                tree, result = result
                trees.append(tree)
            state[seats] = result
        if save_policy:
            cache.add((t, seats), trees)
        finished = np.flatnonzero(rollout.done[t] & active[t])
        if len(finished):
            for state in states:
                state[finished] = 0
    if cache is not None:
        cache.flush()
    return boundaries


class RecurrentBatches:
    def __init__(self, adapter, rollout, train, old, references):
        self.adapter, self.rollout = adapter, rollout
        self.chunks = EpisodeChunks(rollout.active, train.recurrent_chunk_len, train.recurrent_burn_in)
        self.minibatch = train.minibatch
        self.models = (old, *references)
        self.cache = FrozenPolicyCache(rollout.active, train.minibatch, adapter.device)
        frozen = replay_frames(adapter, self.models, rollout, self.chunks.length, cache=self.cache)
        self.frozen = frozen if self.cache.storage is None else ()
        # Only the rollout policy retains its existing sampling graphs across updates.
        adapter.drop_actors(references)
        self.boundaries = rollout.frame_boundaries

    def refresh(self, model):
        self.boundaries, = replay_frames(self.adapter, (model,), self.rollout, self.chunks.length,
                                        burn_in=self.chunks.burn_in)

    def batches(self, rng):
        return self.chunks.batches(rng, self.minibatch)

    def inputs(self, times, seats):
        public, private = self.adapter.rows(self.rollout.frames, times.ravel(), seats.ravel(), self.adapter.device)
        sequence = {key: column.unflatten(0, times.shape) for key, column in public.items()}
        return sequence, public, private

    def predict(self, model, ids, *, auxiliary, command_features):
        times, seats, live = self.chunks.indices(ids)
        index = times[live], seats[live]
        pick = np.flatnonzero(live.ravel())
        sequence, public, private = self.inputs(times, seats)
        device = self.adapter.device
        live_tensor = to_device(live, device)
        pick_tensor = to_device(pick, device)
        burn = bool(self.chunks.burn_in)
        state = self.chunks.state(self.boundaries, ids, burn=burn)
        if burn:
            t, s, prefix_live = self.chunks.indices(ids, burn=True)
            prefix, _, _ = self.inputs(t, s)
            with torch.no_grad():
                state = self.adapter.burn_in(model, prefix, state, to_device(prefix_live, device))
        prediction = self.adapter.forward_chunk(model, sequence, state, live_tensor, pick_tensor,
                                                auxiliary=auxiliary, with_command_features=command_features)
        if self.frozen:
            with torch.no_grad():
                frozen = tuple(
                    self.adapter.forward_chunk(ref, sequence, self.chunks.state(boundary, ids),
                                               live_tensor, pick_tensor).policy
                    for ref, boundary in zip(self.models, self.frozen, strict=True))
        else:
            frozen = self.cache.read(index, prediction.policy)
        if not live.all():
            public = {k: v[pick_tensor] for k, v in public.items()}
            private = {k: v[pick_tensor] for k, v in private.items()}
        return index, public, private, prediction, frozen
