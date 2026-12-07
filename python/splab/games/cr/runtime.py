"""Resolve the installed CR bridge at the simulator boundary."""

from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path
from shutil import which


@dataclass(frozen=True)
class Runtime:
    install: Path
    tables: Path
    java_home: Path | None


def prepare_runtime() -> Runtime:
    base = Path("/home/sky/.local/share/crforge")
    required = {"CRFORGE_INSTALL": base / "install", "CRFORGE_TABLES": base / "tables/16.635.8"}
    java = os.environ.get("JAVA_HOME")
    if java is not None or (base / "jdk").is_dir():
        required["JAVA_HOME"] = base / "jdk"
    paths = {}
    for name, default in required.items():
        raw = os.environ.get(name)
        value = Path(raw).expanduser() if raw is not None else default
        if raw == "" or not value.is_dir() or name == "JAVA_HOME" and not (value / "bin" / "java").is_file():
            raise RuntimeError(f"{name}={value} is unavailable. Set {name} to the installed crforge runtime path.")
        paths[name] = value.resolve()
    if "JAVA_HOME" in paths:
        os.environ["JAVA_HOME"] = str(paths["JAVA_HOME"])
    elif which("java") is None:
        raise RuntimeError("Java is unavailable. Set JAVA_HOME to the installed crforge JDK.")
    if find_spec("crforge_env") is None:
        raise RuntimeError("crforge_env is unavailable. Install the crforge Python bridge in the pytorch environment "
                           "or add its Python package directory to PYTHONPATH.")
    return Runtime(paths["CRFORGE_INSTALL"], paths["CRFORGE_TABLES"], paths.get("JAVA_HOME"))
