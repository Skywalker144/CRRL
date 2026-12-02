"""Configuration and Python entry points for the native arena."""

from enum import IntEnum
import json

from ... import ROOT

try:
    from . import _arena
except ImportError as error:
    raise RuntimeError(f"LoL arena import failed. Run bash scripts/build.sh --lol. {error}") from error
SPEC = ROOT / "spec" / "aatrox_lv6.json"
CHAMPIONS = tuple(_arena.CHAMPIONS)
CHAMPION_SPECS = SPEC.parent / "champions"
Batch, Duel = _arena.Batch, _arena.Duel
NUM_CMDS, NUM_DIRS, NUM_DISTS = _arena.NUM_CMDS, _arena.NUM_DIRS, _arena.NUM_DISTS
MAX_ENTITIES, AATROX_ENTITY_LIMIT = _arena.MAX_ENTITIES, _arena.AATROX_ENTITY_LIMIT
ENTITY_KINDS = {name: i for i, name in enumerate(_arena.ENTITY_KINDS)}
NUM_ENTITY_KINDS = _arena.NUM_ENTITY_KINDS
OBS_NAMES = {key: tuple(names) for key, names in _arena.OBS_FIELDS.items()}
FIELDS = {key: {name: i for i, name in enumerate(names)} for key, names in OBS_NAMES.items()}
OBS_SHAPES = {
    "global_feat": (len(OBS_NAMES["global_feat"]),),
    "global_cats": (len(OBS_NAMES["global_cats"]),),
    "fighter_feat": (2, len(OBS_NAMES["fighter_feat"])),
    "fighter_cats": (2, len(OBS_NAMES["fighter_cats"])),
    "entity_feat": (MAX_ENTITIES, len(OBS_NAMES["entity_feat"])),
    "entity_cats": (MAX_ENTITIES, len(OBS_NAMES["entity_cats"])),
    "entity_mask": (MAX_ENTITIES,),
    "legal_cmd": (NUM_CMDS,),
    "uses_dir": (NUM_CMDS,),
    "uses_dist": (NUM_CMDS,),
    "privileged_feat": (len(OBS_NAMES["privileged_feat"]),),
    "belief_target": (len(OBS_NAMES["belief_target"]),),
    "belief_cast": (len(OBS_NAMES["belief_cast"]),),
}
ENCODER_FIELDS = ("global_feat", "global_cats", "fighter_feat", "fighter_cats",
                  "entity_feat", "entity_cats", "entity_mask")
ACTION_FIELDS = ("legal_cmd", "uses_dir", "uses_dist")
ENTITY_FIELDS = ("entity_feat", "entity_cats", "entity_mask")


def global_fields(enable_bushes=False):
    base = OBS_NAMES["global_feat"]
    return base + tuple(_arena.VISION_FIELDS) if enable_bushes else base


def select_obs(obs, index):
    return {key: value[index] for key, value in obs.items()}


def entity_limit(spec):
    return AATROX_ENTITY_LIMIT if spec_champions(spec) == ("aatrox",) else MAX_ENTITIES


def trim_entities(obs, count):
    return {key: value[..., :count] if key == "entity_mask"
            else value[..., :count, :] if key in ENTITY_FIELDS else value for key, value in obs.items()}

METRICS = tuple(_arena.METRIC_NAMES)
SEAT_METRICS = tuple(_arena.SEAT_METRIC_NAMES)


class Cmd(IntEnum):
    NOOP, MOVE, ATTACK, Q, W, E, R, FLASH, STOP, CHASE, ATTACK_MOVE = range(11)


def load_spec(path=SPEC, **arena):
    with open(path, encoding="utf-8") as file:
        spec = json.load(file)
    spec["arena"].update(arena)
    return spec


def load_champion(champion, **arena):
    if champion not in CHAMPIONS:
        raise ValueError(f"Unknown champion: {champion}")
    return load_spec(CHAMPION_SPECS / f"{champion}.json", **arena)


def parse_champions(value):
    if isinstance(value, str):
        if value.strip().lower() == "all":
            return CHAMPIONS
        value = value.split(",")
    names = tuple(name.strip().lower() for name in value)
    if not names or any(name not in CHAMPIONS for name in names):
        raise ValueError(f"Expected champion IDs from {', '.join(CHAMPIONS)}, or all")
    return names


def spec_champions(spec):
    specs = (spec,) if isinstance(spec, dict) else spec
    return tuple(dict.fromkeys(item.get("champion", "aatrox") for item in specs))
