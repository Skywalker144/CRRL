"""Standalone top lane. Importing the simulator does not load a policy or another game."""

from enum import IntEnum

from . import _toplane

Batch = _toplane.Batch
Cmd = IntEnum("Cmd", {name: i for i, name in enumerate(_toplane.COMMANDS)})
Kind = IntEnum("Kind", {name: i for i, name in enumerate(_toplane.KINDS)})
ITEMS = tuple(_toplane.ITEMS)
Item = IntEnum("Item", {
    item["name"].upper().replace("'", "").replace(" ", "_"): i for i, item in enumerate(ITEMS)
})
FIELDS = {key: {name: i for i, name in enumerate(names)} for key, names in _toplane.FIELDS.items()}
N_DIR = _toplane.DIRECTIONS
N_DIST = _toplane.DISTANCES
DT = _toplane.DT
