"""Update-local FP32 policy logits indexed by rollout frame and seat."""

from dataclasses import replace

import numpy as np
import torch


def device_cache_budget(device, minibatch):
    free, total = torch.cuda.mem_get_info(device)
    limit = int(total * torch.cuda.get_per_process_memory_fraction(device.index))
    allocated = torch.cuda.memory_allocated(device)
    reusable = torch.cuda.memory_reserved(device) - allocated
    # Activation memory grows with minibatch size. Count idle allocator memory
    # since the previous update may have returned its cache to that allocator.
    headroom = max(8 * 2**30, minibatch * 8 * 2**20)
    return min(free + reusable, limit - allocated) - headroom


class FrozenPolicyCache:
    def __init__(self, active, minibatch, device):
        self.rows = int(active.sum())
        self.ids = np.empty(active.shape, dtype=np.intp)
        self.minibatch = minibatch
        self.device = device
        self.offset = self.pending = 0
        self.storage = self.staging = self.views = None
        self.filling = True

    def _allocate(self, logits):
        size = self.rows * sum(v[0].numel() * v.element_size() for parts in logits for v in parts)
        budget = (device_cache_budget(self.device, self.minibatch)
                  if self.device.type == "cuda" else 3 * 2**30)
        if size <= budget:
            try:
                self.storage = tuple(tuple(v.new_empty((self.rows, *v.shape[1:])) for v in parts)
                                     for parts in logits)
                return
            except torch.OutOfMemoryError:
                # Free memory can change between the budget check and allocation.
                pass
        # Bound pageable host storage for unusually large rollouts or ensembles.
        if size > 3 * 2**30 or self.device.type != "cuda":
            self.filling = False
            return
        self.event = torch.cuda.Event()
        self.staging = tuple(tuple(torch.empty((self.minibatch, *v.shape[1:]), dtype=v.dtype, pin_memory=True)
                                   for v in parts) for parts in logits)
        self.views = tuple(tuple(v.numpy() for v in parts) for parts in self.staging)
        self.storage = tuple(tuple(np.empty((self.rows, *v.shape[1:]), dtype=v.dtype)
                                   for v in parts) for parts in self.views)

    def add(self, index, policies):
        logits = [(p.cmd, *(h.logits[:, h.inactive_prefix:] for h in p.heads)) for p in policies]
        if self.storage is None:
            self._allocate(logits)
            if not self.filling:
                return
        self.flush()
        count = len(logits[0][0])
        end = self.offset + count
        self.ids[index] = np.arange(self.offset, end)
        if self.staging is None:
            for source, storage in zip(logits, self.storage, strict=True):
                for value, target in zip(source, storage, strict=True):
                    target[self.offset:end].copy_(value)
            self.offset = end
            return
        # Recurrent replay writes all live seats at a frame, independently of
        # the minibatch size that determines the staging capacity.
        for start in range(0, count, self.minibatch):
            self.flush()
            stop = min(start + self.minibatch, count)
            for source, buffers in zip(logits, self.staging, strict=True):
                for value, buffer in zip(source, buffers, strict=True):
                    buffer[:stop - start].copy_(value[start:stop], non_blocking=True)
            self.event.record(torch.cuda.current_stream(self.device))
            self.pending = stop - start

    def flush(self):
        if self.pending:
            self.event.synchronize()
            end = self.offset + self.pending
            for storage, views in zip(self.storage, self.views, strict=True):
                for array, view in zip(storage, views, strict=True):
                    array[self.offset:end] = view[:self.pending]
            self.offset, self.pending = end, 0

    def read(self, index, layout):
        # Legality and active heads depend only on the observation. Use the live
        # policy's masks and move only the cached reference logits.
        ids = self.ids[index]
        if self.staging is None:
            ids = torch.from_numpy(ids).to(self.device, non_blocking=True)
            values = (tuple(v.index_select(0, ids) for v in parts) for parts in self.storage)
            return tuple(self._policy(layout, parts) for parts in values)
        self.event.synchronize()
        count = len(ids)
        policies = []
        for storage, buffers, views in zip(self.storage, self.staging, self.views, strict=True):
            values = []
            for array, buffer, view in zip(storage, buffers, views, strict=True):
                np.take(array, ids, axis=0, out=view[:count], mode="clip")
                values.append(buffer[:count].to(self.device, non_blocking=True))
            policies.append(self._policy(layout, values))
        self.event.record(torch.cuda.current_stream(self.device))
        return policies

    @staticmethod
    def _policy(layout, values):
        heads = []
        for head, logits in zip(layout.heads, values[1:], strict=True):
            if head.inactive_prefix:
                # The normalized dummy rows are deterministic for both policies.
                logits = torch.cat((head.logits[:, :head.inactive_prefix].detach(), logits), dim=1)
            heads.append(replace(head, logits=logits))
        return replace(layout, cmd=values[0], heads=tuple(heads))
