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


def policy_step(model, z, u, bf16=True):
    if u.is_cuda:
        n = z["events"].shape[2]
        bucket = event_bucket(n)
        if n != bucket:
            # Match Graph's tensor shapes in eager BF16 inference. Different
            # reduction kernels can otherwise move a common draw across a CDF edge.
            z = {**z, "events": pad(z["events"], (0, 0, 0, bucket - n))}
    with torch.autocast(u.device.type, dtype=torch.bfloat16, enabled=u.is_cuda and bf16,
                        cache_enabled=False):
        cmd, pos, value, _, shape = model(z, with_shape=True)
    c, g = sample_heads(cmd, pos, u)
    play = c != 0
    actions = torch.stack((c, g.masked_fill(~play, 0)), -1)
    terms = torch.stack((chosen(cmd, c), chosen(row(pos, (c - 1).clamp_min(0)), g).masked_fill(~play, 0)), -1)
    return actions, terms, value.sigmoid(), shape


class Packet:
    def __init__(self, z, u, bucket, rows, device):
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
        self.arrays = {}
        self.fields = {}
        for key, (start, end, shape, dtype) in slices.items():
            self.arrays[key] = self.host.numpy()[start:end].view(dtype).reshape(shape)
            td = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            self.fields[key] = self.gpu[start:end].view(td).reshape(shape)
        self.uniforms = self.fields.pop("uniforms")
        self.graph = None
        self.out = None

    def write(self, z, u, *, seats=None):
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
        self.gpu.copy_(self.host, non_blocking=True)


class Actor:
    def __init__(self, model, device, graphs=True, bf16=True):
        self.model = model
        self.device = torch.device(device)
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

    def __call__(self, z, u, *, padded_rows=None, seats=None):
        if self.device.type == "cpu":
            if seats is not None:
                z = {key: value[seats] for key, value in z.items()}
            return policy_step(self.model, {k: torch.from_numpy(v) for k, v in z.items()},
                               torch.from_numpy(u), self.bf16)
        if self._failed:
            raise GraphCaptureError("Actor CUDA Graph group was invalidated by an earlier capture failure")
        n = z["events"].shape[2]
        bucket = event_bucket(n)
        rows = len(u) if padded_rows is None else padded_rows
        key = (rows, bucket, u.shape[1])
        if key not in self.packets:
            self.packets[key] = Packet(z, u, bucket, rows, self.device)
        p = self.packets[key]
        p.write(z, u, seats=seats)
        if not self.graphs:
            return tuple(x[:len(u)] for x in policy_step(self.model, p.fields, p.uniforms, self.bf16))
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
                        policy_step(self.model, p.fields, p.uniforms, self.bf16)
                stream.wait_stream(warmup)
                graph = torch.cuda.CUDAGraph()
                self._graphs.append(graph)
                try:
                    with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                        out = policy_step(self.model, p.fields, p.uniforms, self.bf16)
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
        return tuple(x[:len(u)] for x in p.out)
