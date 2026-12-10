"""EtaZero-style sectioned profiles, with ordered includes and local overlays."""

from pathlib import Path
import re
import shlex
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from . import ROOT
from .config import Config, FILES, PARTS, Network, inactive_fields

GROUPS = {
    "environment": ("arena", "sampling"),
    "network": ("encoder", "policy", "critic"),
    "selfplay": ("surrogate", "magnet", "exploration", "prior", "league", "p2sro"),
    "train": ("training", "optimizer", "learning_rate", "precision", "loss", "rollout"),
    "run": ("budget", "checkpoints", "evaluation", "logging"),
}


def profile_path(path: str | Path, filename: str) -> Path:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    path = path.resolve()
    return path / filename if path.is_dir() else path


def default_output(path: str | Path, filename: str = "run.cfg") -> Path:
    directory = profile_path(path, filename).parent
    if not directory.is_relative_to(ROOT / "configs"):
        raise ValueError("Profiles outside the repository's configs/ require an explicit output directory")
    return ROOT / "data" / directory.relative_to(ROOT / "configs")


def read_sections(path: Path, allowed: dict, aliases: dict | None = None) -> dict:
    """Return converted settings and the sources of their last assignments."""
    aliases = aliases or {}
    settings = {section: {} for section in allowed}
    origins = {}

    def read(source: Path, ancestors: tuple[Path, ...], local: bool = True) -> None:
        source = source.resolve()
        if source in ancestors:
            raise ValueError("Configuration include cycle: " + " -> ".join(map(str, (*ancestors, source))))
        section = None
        seen = set()
        for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            where = f"{source}:{line_number}"
            if not line or line.startswith(("#", ";")):
                continue
            if line.startswith("@"):
                include = re.fullmatch(r"@include(?:\s*=\s*|\s+)(.+)", line)
                words = shlex.split(include[1], comments=True) if include else []
                if len(words) != 1:
                    raise ValueError(f"{where}: expected @include path")
                read(source.parent / words[0], (*ancestors, source))
                continue
            if line.startswith("["):
                header = re.fullmatch(r"\[([^]]+)\]\s*(?:[#;].*)?", line)
                section = aliases.get(header[1], header[1]) if header else None
                if section not in allowed:
                    raise ValueError(f"{where}: unknown section {line!r}")
                continue
            key, equals, value = line.partition("=")
            key = key.strip()
            if section is None or not equals or not re.fullmatch(r"[\w.-]+", key):
                raise ValueError(f"{where}: expected key = value in a section")
            entry = (section, key)
            if entry in seen:
                raise ValueError(f"{where}: duplicate key {section}.{key}")
            seen.add(entry)
            schema = allowed[section]
            if schema is not None and key not in schema:
                raise ValueError(f"{where}: unknown key {section}.{key}")
            try:
                settings[section][key] = convert(value, schema[key] if schema is not None else str)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{where}: {section}.{key}: {error}") from error
            origins[entry] = source
        override = source.with_name(source.name + ".local")
        if local and override.is_file():
            read(override, (*ancestors, source), False)

    read(Path(path), ())
    return settings, origins


def convert(value: str, kind: type):
    parts = shlex.split(value, comments=True)
    if get_origin(kind) is tuple:
        cleaned = " ".join(parts)
        if not cleaned:
            return ()
        item_type = get_args(kind)[0]
        return tuple(item_type(part.strip()) for part in cleaned.split(","))
    if get_origin(kind) is UnionType:
        if not parts:
            return None
        kind = get_args(kind)[0]
    if len(parts) != 1:
        raise ValueError("expected one value")
    if kind is bool:
        if parts[0] not in ("true", "false"):
            raise ValueError("expected true or false")
        return parts[0] == "true"
    return kind(parts[0])


def load_profile(path: str | Path) -> tuple[Config, Path | None]:
    directory = profile_path(path, "run.cfg").parent
    data = {}
    output = None
    for section, cls in PARTS.items():
        schema = get_type_hints(cls)
        if section == "run":
            schema["run_dir"] = str
        settings, origins = read_sections(directory / FILES[section], {section: schema},
                                          {name: section for name in GROUPS[section]})
        if section in ("network", "train"):
            n = Network(**settings[section]) if section == "network" else data["network"]
            if keys := settings[section].keys() & inactive_fields(section, n.arch, n.memory_mode):
                raise ValueError(f"Settings {sorted(keys)} require a matching network mode in {directory / FILES[section]}")
        if section == "run" and (value := settings[section].pop("run_dir", None)) is not None:
            output = (origins["run", "run_dir"].parent / value).resolve()
        data[section] = cls(**settings[section])
    return Config(**data).validate(), output


def builtin_profiles() -> tuple[Path, ...]:
    return tuple(sorted(path.parent for path in (ROOT / "configs").rglob("run.cfg")))
