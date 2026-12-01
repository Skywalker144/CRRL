"""SPLab version-local runtime."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
__version__ = ROOT.name.removeprefix("SPLab_V")
