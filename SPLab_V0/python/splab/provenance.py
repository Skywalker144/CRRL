"""Durable run artifacts and process leases."""

from contextlib import contextmanager
import fcntl
import hashlib
import io
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile
from tempfile import NamedTemporaryFile
from typing import Callable


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))



def atomic(path: Path, writer: Callable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    atomic(path, lambda stream: stream.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()))


def write_text(path: Path, value: str) -> None:
    atomic(path, lambda stream: stream.write(value.encode()))


def save(path: Path, value) -> None:
    import torch
    atomic(path, lambda stream: torch.save(value, stream))


def load(path: Path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def cpu_state(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(item) for item in value)
    return value


def append_metric(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def reconcile_metrics(path: Path, completed: int, last: dict | None) -> None:
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            if row["update"] >= completed:
                break
            records.append(row)
    if last is not None:
        records.append(last)
    write_text(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in records))


@contextmanager
def lease(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Run already holds {path}") from error
        yield stream.fileno()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def snapshot_source(output: Path, root: Path, device: str) -> None:
    output = output.resolve()
    def git(*args: str):
        return subprocess.run(["git", "-C", str(root), *args], check=False, capture_output=True)

    status = git("status", "--porcelain", "--", ".")
    head = git("rev-parse", "HEAD")
    packages = {}
    for name in ("torch", "numpy", "scipy", "JPype1", "crforge-env", "pybind11"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    metadata = dict(commit=head.stdout.decode().strip() if not head.returncode else None,
                    dirty=bool(status.stdout) if not status.returncode else None, python=platform.python_version(),
                    platform=platform.platform(), cpu=platform.machine(), cpu_count=os.cpu_count(),
                    device=device, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    packages=packages)
    if device.startswith("cuda"):
        import torch
        metadata["gpu"] = torch.cuda.get_device_name(device)
        metadata["cuda"] = torch.version.cuda
        index = torch.device(device).index
        fraction = torch.cuda.get_per_process_memory_fraction(index)
        if fraction < 1:
            metadata["allocator_limit_mib"] = round(fraction * torch.cuda.get_device_properties(index).total_memory / 2**20)

    def archive(stream):
        with tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for path in sorted(root.iterdir()):
                if path.name not in {"data", "runs", "build", "tmp"} and not path.name.startswith("."):
                    def include(info):
                        parts = Path(info.name).parts
                        if ("__pycache__" in parts or "local_assets" in parts
                                or (root / info.name).is_relative_to(output)
                                or Path(info.name).suffix in {".pyc", ".so", ".pt", ".local"}):
                            return None
                        return info
                    tar.add(path, arcname=path.name, filter=include)
            for name in ("README.md", "RULES.md", "AGENTS.md", "new_version.sh"):
                if (root.parent / name).is_file():
                    tar.add(root.parent / name, arcname=f"repository/{name}")
            content = json.dumps(metadata, indent=2).encode()
            info = tarfile.TarInfo("source.json")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))

    atomic(output / "source.tar.gz", archive)
    write_json(output / "source.json", metadata)
