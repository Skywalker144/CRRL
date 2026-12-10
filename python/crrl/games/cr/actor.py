"""Pinned single-transfer actor, with CUDA graphs per public-history length bucket."""

import threading
import time

import numpy as np
import torch
from torch.nn.functional import pad
from ...core.action_space import chosen, row

_STREAM_LOCK = threading.Lock()
_FREE_STREAMS: dict[int, list[torch.cuda.ExternalStream]] = {}
_WARMUP_STREAMS: dict[int, torch.cuda.ExternalStream] = {}


class GraphCaptureError(RuntimeError):
    """Raised when CUDA Graph capture fails and invalidates the actor's graph group."""


def _new_nonblocking_stream(idx: int) -> torch.cuda.ExternalStream:
    from cuda.bindings import runtime as cudart

    with torch.cuda.device(idx):
        err, raw = cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking)
    if err != cudart.cudaError_t.cudaSuccess or not int(raw):
        raise RuntimeError(f"cudaStreamCreateWithFlags failed: {err}")
    return torch.cuda.ExternalStream(int(raw), device=idx)


def _warmup_stream(device: torch.device) -> torch.cuda.ExternalStream:
    idx = torch.cuda.current_device() if device.index is None else device.index
    with _STREAM_LOCK:
        stream = _WARMUP_STREAMS.get(idx)
        if stream is None:
            stream = _WARMUP_STREAMS[idx] = _new_nonblocking_stream(idx)
        return stream


def _acquire_capture_stream(device: torch.device) -> tuple[torch.cuda.ExternalStream, int]:
    idx = torch.cuda.current_device() if device.index is None else device.index
    with _STREAM_LOCK:
        free = _FREE_STREAMS.get(idx)
        if free:
            return free.pop(), idx
    return _new_nonblocking_stream(idx), idx


def _release_capture_stream(stream: torch.cuda.ExternalStream | None, idx: int | None) -> None:
    if stream is None or idx is None:
        return
    with _STREAM_LOCK:
        _FREE_STREAMS.setdefault(idx, []).append(stream)


def sample_heads(cmd, pos, u):
    def draw(logp, uniform):
        cdf = logp.exp().cumsum(-1)
        return (cdf <= uniform[:, None] * cdf[:, -1:]).sum(-1).clamp_max(cdf.shape[-1] - 1)

    c = draw(cmd, u[:, 0])
    g = draw(pos[torch.arange(len(c), device=c.device), (c - 1).clamp_min(0)], u[:, 1])
    return c, g


def sample_cdf(cmd, pos, u):
    c, g = sample_heads(cmd, pos, u)
    return torch.where(c == 0, 0, 1 + (c - 1) * 576 + g)


def event_bucket(n):
    return max(8, 1 << (n - 1).bit_length())


def policy_step(model, z, u, bf16=True, frame_state=None):
    if u.is_cuda and "events" in z:
        n = z["events"].shape[2]
        bucket = event_bucket(n)
        if n != bucket:
            # Match Graph's tensor shapes in eager BF16 inference. Different
            # reduction kernels can otherwise move a common draw across a CDF edge.
            z = {**z, "events": pad(z["events"], (0, 0, 0, bucket - n))}
    with torch.autocast(u.device.type, dtype=torch.bfloat16, enabled=u.is_cuda and bf16,
                        cache_enabled=False):
        if frame_state is None:
            cmd, pos, value, _, shape = model(z, with_shape=True, with_value=getattr(model, "rollout_values", True))
        else:
            (cmd, pos, value, _, shape), frame_state = model(z, with_shape=True, with_value=False,
                                                            frame_state=frame_state)
    c, g = sample_heads(cmd, pos, u)
    play = c != 0
    actions = torch.stack((c, g.masked_fill(~play, 0)), -1)
    terms = torch.stack((chosen(cmd, c), chosen(row(pos, (c - 1).clamp_min(0)), g).masked_fill(~play, 0)), -1)
    out = actions, terms, value.sigmoid() if value is not None else None, shape
    return out if frame_state is None else (*out, frame_state)


def actor_forward(model, z, u, bf16, frame_state, mode):
    if mode == "sample":
        return policy_step(model, z, u, bf16, frame_state)
    with torch.autocast(u.device.type, dtype=torch.bfloat16, enabled=u.is_cuda and bf16,
                        cache_enabled=False):
        if mode == "state":
            return (model.advance_frame(z, frame_state),)
        (cmd, pos, _, mask), frame_state = model(z, with_value=False, frame_state=frame_state)
        return cmd, pos, mask, frame_state


class Packet:
    def __init__(self, z, u, bucket, rows, device, frame_state=None, *, buffered=False):
        slices = {}
        offset = 0
        for key, v in {**z, "uniforms": u}.items():
            shape = list(v.shape)
            shape[0] = rows
            if key == "events":
                shape[2] = bucket
            offset = (offset + 7) // 8 * 8
            size = int(np.prod(shape)) * v.dtype.itemsize
            slices[key] = (offset, offset + size, shape, v.dtype)
            offset += size
        self.host = torch.empty(offset, dtype=torch.uint8, pin_memory=True)
        self.gpu = torch.empty_like(self.host, device=device)
        self.fields = {}
        slots = [self.host]
        if buffered:
            slots.extend(torch.empty_like(self.host, pin_memory=True) for _ in range(3))
        self.host_slots = []
        for host in slots:
            views = {k: host.numpy()[start:end].view(dtype).reshape(shape)
                     for k, (start, end, shape, dtype) in slices.items()}
            self.host_slots.append((host, views, torch.cuda.Event() if buffered else None))
        self.writes = 0
        self.arrays = self.host_slots[0][1]
        for key, (start, end, shape, dtype) in slices.items():
            td = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            self.fields[key] = self.gpu[start:end].view(td).reshape(shape)
        self.uniforms = self.fields.pop("uniforms")
        self.frame_state = (frame_state.new_empty((rows, *frame_state.shape[1:]))
                            if frame_state is not None else None)
        self.graph = None
        self.out = None

    def write(self, z, u, *, seats=None, frame_state=None):
        # Sequential policy replay can enqueue the next frame before its previous
        # host copy completes. Protect each pinned source until that copy finishes.
        slot = self.writes % len(self.host_slots)
        host, self.arrays, copied = self.host_slots[slot]
        if copied is not None and self.writes >= len(self.host_slots):
            copied.synchronize()
        rows = len(u)
        for k, v in z.items():
            dest = self.arrays[k]
            if k == "events":
                n = v.shape[2]
                dest[:, :, n:] = 0
                dest = dest[:, :, :n]
            if seats is None:
                dest[:rows] = v
            else:
                np.take(v, seats, axis=0, out=dest[:rows], mode="clip")
            dest[rows:] = dest[rows - 1:rows]
        self.arrays["uniforms"][:rows] = u
        self.arrays["uniforms"][rows:] = 0
        self.gpu.copy_(host, non_blocking=True)
        if copied is not None:
            copied.record(torch.cuda.current_stream(self.gpu.device))
        self.writes += 1
        if self.frame_state is not None:
            self.frame_state[:rows].copy_(frame_state)
            self.frame_state[rows:].zero_()


class Actor:
    def __init__(self, model, device, graphs=True, bf16=True):
        self.model = model
        self.device = torch.device(device)
        for name in ("event_lstm", "frame_lstm"):
            lstm = getattr(model, name, None)
            if lstm is not None:
                lstm.flatten_parameters()
        self.graphs = graphs
        self.bf16 = bf16
        capture = self.graphs and self.device.type == "cuda"
        self.pool = torch.cuda.graphs.graph_pool_handle() if capture else None
        if capture:
            self.stream, self._device_idx = _acquire_capture_stream(self.device)
        else:
            self.stream, self._device_idx = None, None
        self.packets = {}
        self._graphs = []
        self._failed = False
        self.capture_s = 0.0

    def _retire(self, *, recycle_stream: bool) -> None:
        for packet in self.packets.values():
            packet.graph = None
            packet.out = None
        self.packets.clear()
        for graph in self._graphs:
            if recycle_stream:
                graph.reset()
            else:
                try:
                    graph.reset()
                except Exception:
                    pass
        self._graphs.clear()
        stream, idx = self.stream, self._device_idx
        self.stream = self._device_idx = self.pool = None
        if recycle_stream:
            _release_capture_stream(stream, idx)

    def close(self, *, synchronize: bool = True) -> None:
        if self.stream is None and not self._graphs and not self.packets:
            return
        if synchronize and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._retire(recycle_stream=not self._failed)

    def __call__(self, z, u, *, padded_rows=None, seats=None, frame_state=None, mode="sample"):
        if self.device.type == "cpu":
            if seats is not None:
                z = {key: value[seats] for key, value in z.items()}
            return actor_forward(self.model, {k: torch.from_numpy(v) for k, v in z.items()},
                                 torch.from_numpy(u), self.bf16, frame_state, mode)
        if self._failed:
            raise GraphCaptureError("Actor CUDA Graph group was invalidated by an earlier capture failure")
        bucket = event_bucket(z["events"].shape[2]) if "events" in z else 0
        rows = len(u) if padded_rows is None else padded_rows
        key = (rows, bucket, u.shape[1], mode)
        if key not in self.packets:
            self.packets[key] = Packet(z, u, bucket, rows, self.device, frame_state, buffered=mode != "sample")
        p = self.packets[key]
        p.write(z, u, seats=seats, frame_state=frame_state)

        def forward():
            return actor_forward(self.model, p.fields, p.uniforms, self.bf16, p.frame_state, mode)

        if not self.graphs:
            return tuple(x[:len(u)] if x is not None else None for x in forward())
        with torch.cuda.device(self.device):
            if p.graph is None:
                begin = time.perf_counter()
                stream = self.stream
                warmup = _warmup_stream(self.device)
                current = torch.cuda.current_stream(self.device)
                # Warm up on a dedicated side stream so self.stream never executes outside
                # capture; cuBLAS/cuBLASLt workspaces for self.stream then live in self.pool.
                warmup.wait_stream(current)
                with torch.cuda.stream(warmup):
                    for _ in range(2):
                        forward()
                stream.wait_stream(warmup)
                graph = torch.cuda.CUDAGraph()
                self._graphs.append(graph)
                try:
                    with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                        out = forward()
                except BaseException as error:
                    if torch.cuda.current_stream(self.device) != current:
                        torch.cuda.set_stream(current)
                    self._retire(recycle_stream=False)
                    self._failed = True
                    raise GraphCaptureError(f"CUDA Graph capture failed: {error}") from error
                current.wait_stream(stream)
                p.out = out
                p.graph = graph
                self.capture_s += time.perf_counter() - begin
            p.graph.replay()
        # The rollout consumes these outputs before the next packet reuses the pool.
        return tuple(x[:len(u)] if x is not None else None for x in p.out)
