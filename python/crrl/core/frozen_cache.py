"""Update-local FP32 policy logits for replay across stateless learner epochs."""

from dataclasses import replace

import numpy as np
import torch


class FrozenPolicyCache:
    def __init__(self, active, minibatch, device):
        self.rows = int(active.sum())
        self.ids = np.empty(active.shape, dtype=np.intp)
        self.minibatch = minibatch
        self.device = device
        self.event = torch.cuda.Event()
        self.offset = self.pending = 0
        self.storage = self.staging = self.views = None
        self.filling = True

    def add(self, index, policies):
        logits = [(p.cmd, *(h.logits[:, h.inactive_prefix:] for h in p.heads)) for p in policies]
        if self.storage is None:
            # Bound pageable host storage for unusually large rollouts or ensembles.
            size = self.rows * sum(v[0].numel() * v.element_size() for parts in logits for v in parts)
            if size > 3 * 2**30:
                self.filling = False
                return
            self.staging = tuple(tuple(torch.empty((self.minibatch, *v.shape[1:]), dtype=v.dtype, pin_memory=True)
                                       for v in parts) for parts in logits)
            self.views = tuple(tuple(v.numpy() for v in parts) for parts in self.staging)
            self.storage = tuple(tuple(np.empty((self.rows, *v.shape[1:]), dtype=v.dtype)
                                       for v in parts) for parts in self.views)
        self.flush()
        count = len(logits[0][0])
        self.ids[index] = np.arange(self.offset, self.offset + count)
        for source, buffers in zip(logits, self.staging, strict=True):
            for value, buffer in zip(source, buffers, strict=True):
                buffer[:count].copy_(value, non_blocking=True)
        self.event.record(torch.cuda.current_stream(self.device))
        self.pending = count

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
        self.event.synchronize()
        ids = self.ids[index]
        count = len(ids)
        policies = []
        for storage, buffers, views in zip(self.storage, self.staging, self.views, strict=True):
            values = []
            for array, buffer, view in zip(storage, buffers, views, strict=True):
                np.take(array, ids, axis=0, out=view[:count], mode="clip")
                values.append(buffer[:count].to(self.device, non_blocking=True))
            heads = []
            for head, logits in zip(layout.heads, values[1:], strict=True):
                if head.inactive_prefix:
                    # The normalized dummy rows are deterministic for both policies.
                    logits = torch.cat((head.logits[:, :head.inactive_prefix].detach(), logits), dim=1)
                heads.append(replace(head, logits=logits))
            policies.append(replace(layout, cmd=values[0], heads=tuple(heads)))
        self.event.record(torch.cuda.current_stream(self.device))
        return policies
