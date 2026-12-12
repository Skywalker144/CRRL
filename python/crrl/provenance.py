"""Durable run artifacts and process leases."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import io
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tarfile
from tempfile import NamedTemporaryFile
from typing import Callable
from uuid import uuid4
import warnings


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


def _incomplete_json(error):
    suffix = error.doc[error.pos:]
    if not suffix or error.msg.startswith("Unterminated string"):
        return True
    if error.msg == "Expecting value":
        return suffix == "-" or any(word.startswith(suffix) for word in ("true", "false", "null"))
    if error.msg == "Expecting ',' delimiter" and error.doc[error.pos - 1].isdigit():
        return bool(re.fullmatch(r"\.|[eE][+-]?", suffix))
    return error.msg.startswith("Invalid \\u") and bool(re.fullmatch("u[0-9a-fA-F]{0,3}", suffix))


def reconcile_metrics(path: Path, completed: int, last: dict | None) -> None:
    if (type(completed) is not int or completed < 0 or
            (last is not None and (type(last.get("update")) is not int or last["update"] != completed))):
        raise ValueError("Last metric update differs from journal")
    records = []
    previous = 0
    lines = path.read_bytes().splitlines(keepends=True) if path.exists() else ()
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            if isinstance(error, UnicodeDecodeError):
                partial = False
                if error.reason == "unexpected end of data":
                    try:
                        json.loads(line[:error.start].decode("utf-8"))
                    except json.JSONDecodeError as prefix:
                        partial = prefix.msg.startswith("Unterminated string")
            else:
                partial = _incomplete_json(error)
            if (partial and line.lstrip().startswith(b"{") and number == len(lines)
                    and not line.endswith((b"\n", b"\r"))):
                warnings.warn(f"{path}:{number}: truncated final metric discarded", stacklevel=2)
                break
            raise ValueError(f"{path}:{number}: corrupt metric") from error
        update = row.get("update") if isinstance(row, dict) else None
        if type(update) is not int or update <= previous:
            raise ValueError(f"{path}:{number}: invalid or non-increasing metric update")
        json.dumps(row, allow_nan=False)  # Validate even the uncommitted tail.
        previous = update
        if update < completed or (update == completed and last is None):
            records.append(row)
    if last is not None:
        records.append(last)
    previous = 0
    for row in records:
        if row["update"] > previous + 1:
            warnings.warn(f"{path}: missing updates {previous + 1}..{row['update'] - 1}", stacklevel=2)
        previous = row["update"]
    if previous < completed:
        warnings.warn(f"{path}: missing updates {previous + 1}..{completed}", stacklevel=2)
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


def digest_stream(stream) -> str:
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return digest_stream(stream)


def verify_digest(path: Path, expected: str) -> None:
    if digest(path) == expected:
        return
    with path.open("rb") as stream:
        prefix = hashlib.sha256(stream.read(1024 * 1024)).hexdigest()
    if prefix == expected:
        raise ValueError(f"{path}: legacy first-MiB receipt cannot authenticate the entire file")
    raise ValueError(f"{path}: initialization weights changed")


def _environment(root, device):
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

    return metadata


def snapshot_source(output: Path, root: Path, device: str, *, resume=None, recover_initial=False) -> None:
    """Hash normalized archive entries, independent of mtimes and runtime metadata."""
    output = output.resolve()
    initial = output / "source.json"
    archive = output / "source.tar.gz"
    if resume is None and (initial.exists() or archive.exists()):
        if not recover_initial or not archive.is_file():
            raise ValueError("Refusing to overwrite initial source snapshot")
        archive_sha256 = digest(archive)
        if initial.exists():
            recorded = read_json(initial)
            if recorded.get("archive") != archive.name or recorded.get("archive_sha256") != archive_sha256:
                raise ValueError("Initial source archive differs from its receipt")
        else:
            # The archive is published before its sidecar and embeds the original metadata.
            with tarfile.open(archive, "r:gz") as tar:
                with tar.extractfile("source.json") as embedded:
                    recorded = json.load(embedded)
            write_json(initial, dict(recorded, archive=archive.name, archive_sha256=archive_sha256))
        return
    metadata = _environment(root, device)

    def include(info):
        path = Path(info.name)
        if ("__pycache__" in path.parts or "local_assets" in path.parts
                or (root / path).is_relative_to(output) or path.suffix in {".pyc", ".so", ".pt", ".local"}):
            return None
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        return info

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(root.iterdir()):
            if path.name not in {"data", "runs", "build", "tmp"} and not path.name.startswith("."):
                tar.add(path, arcname=path.name, filter=include)
        key = hashlib.sha256(buffer.getbuffer()).hexdigest()
        metadata["source_sha256"] = key
        if resume is not None:
            if not (initial.exists() and archive.exists() and read_json(initial).get("source_sha256") == key):
                archive = output / "sources" / f"{key}.tar.gz"
        content = json.dumps(metadata, indent=2).encode()
        info = tarfile.TarInfo("source.json")
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    if not archive.exists():
        atomic(archive, lambda stream: stream.write(gzip.compress(buffer.getvalue())))
    metadata.update(archive=str(archive.relative_to(output)), archive_sha256=digest(archive))
    if resume is None:
        write_json(initial, metadata)
    else:
        metadata.update(resume, timestamp=datetime.now(timezone.utc).isoformat())
        write_json(output / "resumes" / f"{resume['restored_update']:08d}-{uuid4().hex}.json", metadata)


def record_resume(output, root, config, state, runtime):
    if "levels" in state:
        paths = [level["checkpoint"] for level in state["levels"]]
    elif "active" in state:
        paths = state["active"].values()
    else:
        paths = [state["checkpoint"]]
    settings = json.dumps(config.training_config(), sort_keys=True, allow_nan=False).encode()
    snapshot_source(output, root, config.run.device, resume=dict(
        restored_update=state["update"], start_update=state["update"] + 1,
        checkpoints={path: digest(output / path) for path in paths},
        config_sha256=digest(output / "config.json"), training_config_sha256=hashlib.sha256(settings).hexdigest(),
        runtime=runtime))
