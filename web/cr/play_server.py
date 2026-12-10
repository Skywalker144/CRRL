"""Real-time, single-match Clash Royale workbench. The game thread owns the arena and policy.

The API sends entity and play positions in the blue seat's frame, in engine units.
Action coordinates use the human seat's frame, with row 0 at its own back line.
The legal mask is base64 of 2304 little-endian bits indexed by slot, row, column.
"""

import argparse
import base64
from collections import deque
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from queue import Empty, Queue
import re
import secrets
from threading import Condition, Thread
from time import monotonic, perf_counter
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import numpy as np
import torch
from crrl import ROOT
from crrl.config import Config
from crrl.core.trainer import CHECKPOINT_VERSION, POLICY_KINDS
from crrl.games.cr.actor import sample_cdf
from crrl.games.cr.adapter import (arena_identity, initial_frame_state, make_model, model_inputs, observation_contract,
                                   observation_version, tensors)
from crrl.games.cr.arena import Arena
from crrl.games.cr.catalog import CLASSIC6, CLASSIC_DECKS, Catalog, pool_names
from crrl.games.cr.replays import visible_frame, write_replay
from crrl.games.cr.runtime import prepare_runtime
from crrl.provenance import read_json

DECK_LABELS = {
    "hog-cycle": "2.6 野猪", "log-bait": "自闭飞桶", "xbow": "2.9 速弩",
    "pekka-bridge": "皮卡槌", "golem-night-witch": "石头暗夜", "lava-balloon": "狗球",
}

DATA = ROOT / "data"
REPLAY_DIR = DATA / "human" / "cr" / "replays"
DECK = CLASSIC_DECKS["pekka-bridge"]
CLASSIC_CARDS = frozenset(card for key in CLASSIC6 for card in CLASSIC_DECKS[key])
DECK_BY_CARDS = {frozenset(cards): name for name, cards in CLASSIC_DECKS.items()}


def bots():
    from crforge_env.scripted import ScriptedBot
    from crrl.games.cr.pekka_bot import PekkaBot
    return {"PekkaBot": PekkaBot, "ScriptedBot": ScriptedBot}


STEP_SECONDS = 0.25
SAMPLING = ("normal", "sharp", "greedy")
SPEEDS = (0.5, 1.0, 1.5)
LOG = logging.getLogger(__name__)
PSRO_ID = re.compile(r"p\d+")
META_OPPONENTS = {"PRD Meta-Strategy": "prd", "Nash Meta-Strategy": "nash"}
REPLAY_FILE = re.compile(r"human-\d+-[a-f0-9]{32}\.html")
TOWER_NAMES = ("KingTower", "PrincessTower", "Cannoneer", "DaggerDuchess", "ChefTower")
_TABLES_CACHE = None


def _load_tables():
    global _TABLES_CACHE
    if _TABLES_CACHE is not None:
        return _TABLES_CACHE
    root = prepare_runtime().tables
    tables = {}
    for name in (
        "spells_characters",
        "spells_buildings",
        "spells_other",
        "characters",
        "buildings",
        "area_effect_objects",
        "projectiles",
    ):
        raw = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
        tables[name] = {k: v["columns"] for k, v in raw["rows"].items()}
    _TABLES_CACHE = tables
    return tables


def _building_tile_size(row):
    if row.get("TileSizeOverride") == 2 or (row.get("CollisionRadius") or 0) >= 1200:
        return 4
    if (row.get("CollisionRadius") or 0) <= 500:
        return 2
    return 3


def build_card_meta(arena):
    tables = _load_tables()
    spells = {
        **tables["spells_characters"],
        **tables["spells_buildings"],
        **tables["spells_other"],
    }
    units = {**tables["characters"], **tables["buildings"]}
    aoes = tables["area_effect_objects"]
    projs = tables["projectiles"]
    spell_facts = arena.v.spell_facts()
    unit_facts = arena.v.unit_facts()
    card_types = arena.v.card_types()
    meta = {}

    def unit_entry(name, family="troop"):
        row = units.get(name, {})
        is_building = family in ("building", "tower") or bool(row.get("IsBuilding"))
        return dict(
            family="tower" if family == "tower" else ("building" if is_building else "troop"),
            tile_size=_building_tile_size(row) if is_building else 1,
            range=round((row.get("Range") or 0) / 1000, 2),
            min_range=round((row.get("MinimumRange") or 0) / 1000, 2),
            spell_radius=0.0,
            spell_roll=0.0,
            deploy_ms=int(row.get("DeployTime") or (0 if family == "tower" else 1000)),
            lifetime_ms=int(row.get("LifeTime") or 0),
            enemy_side=False,
            on_water=False,
            on_buildings=False,
            flies=bool(row.get("FlyingHeight")),
            summon_count=1,
        )

    for tower in TOWER_NAMES:
        if tower in units:
            meta[tower] = unit_entry(tower, "tower")

    for name in arena.catalog.names:
        cid = arena.v.card_id(name)
        srow = spells.get(name, {})
        family = card_types.get(cid, "troop")
        uf = unit_facts.get(cid)
        sf = spell_facts.get(cid)
        uname = arena.v.vocabulary[uf.unit] if uf is not None else (
            srow.get("SummonCharacter") or (srow.get("SummonCharactersList") or [None])[0]
        )
        urow = units.get(uname, {}) if uname else {}
        is_building = family == "building" or bool(urow.get("IsBuilding"))
        aoe = aoes.get(srow.get("AreaEffectObject") or urow.get("SpawnAreaEffectObject") or "", {})
        proj = projs.get(srow.get("Projectile") or aoe.get("Projectile") or "", {})
        radius_u = (sf.radius if sf is not None else 0) or srow.get("Radius") or aoe.get("Radius") or proj.get("Radius") or 0
        roll_u = sf.roll if sf is not None else 0
        meta[name] = dict(
            family=family,
            tile_size=_building_tile_size(urow) if is_building else 1,
            range=round(((uf.range if uf is not None else 0) or urow.get("Range") or 0) / 1000, 2),
            min_range=round((urow.get("MinimumRange") or 0) / 1000, 2),
            spell_radius=round(radius_u / 1000, 2),
            spell_roll=round(roll_u / 1000, 2),
            deploy_ms=int(srow.get("CustomDeployTime") or urow.get("DeployTime") or 1000),
            lifetime_ms=int(urow.get("LifeTime") or 0),
            enemy_side=bool(srow.get("CanDeployOnEnemySide")),
            on_water=bool(srow.get("CanPlaceOnWater")),
            on_buildings=bool(srow.get("CanPlaceOnBuildings")),
            flies=bool(urow.get("FlyingHeight")),
            summon_count=int(arena.catalog.cards.get(name, {}).get("summon_count") or 1),
        )
        extra_units = [
            uname,
            srow.get("SummonCharacterSecond"),
            *(srow.get("SummonCharactersList") or ()),
            urow.get("SpawnCharacter"),
            urow.get("DeathSpawnCharacter"),
            proj.get("SpawnCharacter"),
            aoe.get("SpawnCharacter"),
        ]
        for child in extra_units:
            if child and child in units and child not in meta:
                meta[child] = unit_entry(child, "building" if units[child].get("IsBuilding") else "troop")
    return meta


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def psro_opponents(folder):
    manifest = folder / "population.json"
    if not manifest.is_file():
        return {}, {}
    data = json.loads(manifest.read_text())
    root = (folder / "population").resolve()
    ids = [entry["id"] for entry in data["population"]]
    if len(set(ids)) != len(ids) or any(not PSRO_ID.fullmatch(name) for name in ids):
        raise ValueError("invalid PSRO population policy IDs")
    paths = {entry["id"]: folder / entry["file"] for entry in data["population"]}
    if any(not path.is_file() or path.resolve().parent != root for path in paths.values()):
        raise ValueError("PSRO population includes an unavailable checkpoint")
    mixtures = {}
    for label, key in META_OPPONENTS.items():
        if paths and data.get(key) is not None:
            weights = np.asarray(data[key]["weights"], dtype=float)
            if (weights.shape != (len(paths),) or not np.isfinite(weights).all() or (weights < 0).any()
                    or not np.isclose(weights.sum(), 1.0, atol=1e-10, rtol=0)):
                raise ValueError(f"invalid PSRO {key} weights")
            mixtures[label] = (tuple(paths.values()), weights / weights.sum())
    return paths, mixtures


def runs_opponents(root):
    paths, mixtures, classic = {}, {}, set()
    for profile in sorted(root.rglob("config.json")):
        if profile.parent.relative_to(root).parts and any(
                part.startswith(".") for part in profile.parent.relative_to(root).parts):
            continue
        try:
            environment = Config.from_dict(read_json(profile)).environment
        except (OSError, ValueError):
            continue
        run = profile.parent
        name = str(run.relative_to(root))
        labels = {}
        latest = run / "latest.pt"
        if latest.is_file():
            labels[f"{name} / latest.pt"] = latest
        population, meta = psro_opponents(run)
        groups = ("checkpoints", "main", "exploiters")
        for group in groups:
            for file in sorted((run / group).glob("*.pt"), reverse=True):
                labels[f"{name} / {group} / {file.name}"] = file
        labels.update({f"{name} / {label}": file for label, file in population.items()})
        meta = {f"{name} / {label}": mix for label, mix in meta.items()}
        paths.update(labels)
        mixtures.update(meta)
        if environment.deck == "classic6" or (environment.deck == "random" and
                (environment.pool == "full112" or CLASSIC_CARDS.issubset(pool_names(environment.pool)))):
            classic.update(labels)
            classic.update(meta)
    return paths, mixtures, classic


@torch.inference_mode()
def model_decision(net, obs, device, rng, sampling, *, frame_state=None):
    batch = tensors(obs, device)
    bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        if frame_state is None:
            cmd, pos, v_win, mask = net(batch)
        else:
            (cmd, pos, v_win, mask), frame_state = net(batch, frame_state=frame_state)
    u = torch.from_numpy(rng.random((1, 2), dtype=np.float32)).to(device)
    if sampling == "normal":
        action = sample_cdf(cmd, pos, u)
    else:
        legal = mask.any(-1)
        can_play = legal.any(-1, keepdim=True)
        wait = cmd[:, :1]
        slots = cmd[:, 1:].masked_fill(~legal, -torch.inf)
        tiles = pos.masked_fill(~mask, -torch.inf)
        if sampling == "greedy":
            slot = slots.argmax(dim=-1)
            cell = tiles[0, slot].argmax(dim=-1)
            play = can_play[:, 0] & (u[:, 0] >= wait[:, 0].exp())
            action = torch.where(play, 1 + slot * 576 + cell, 0)
        else:
            # Temper only the conditionals, then give the slots their original total play mass.
            slots = torch.where(can_play, slots / 0.6, 0.0).log_softmax(dim=-1)
            play = (slots + (-wait.expm1()).log()).masked_fill(~legal, -torch.inf)
            tiles = torch.where(legal[..., None], tiles / 0.6, 0.0).log_softmax(dim=-1)
            action = sample_cdf(torch.cat((wait, play), dim=-1), tiles, u)
            action = torch.where(can_play[:, 0], action, 0)
    if v_win is None:
        out = int(action.item()), None
    else:
        chosen, win = torch.stack((action.float(), v_win.sigmoid()), dim=1).tolist()[0]
        out = int(chosen), win
    return out if frame_state is None else (*out, frame_state)


class Match:
    """Mutable state, used exclusively on the thread that created it."""

    def __init__(self, arena, checkpoint, device, runs_folder):
        self.arena = arena
        self.checkpoint = checkpoint
        self.runs_folder = runs_folder
        self.device = device
        self.net = None
        self.update = None
        self.opponent = None
        self.checkpoint_classic = False
        self.paused = True
        self._card_meta = build_card_meta(arena)
        self.queue = deque(maxlen=4)
        self.notice_id = 0
        self.action_notice = None
        default_opponent = checkpoint.name if checkpoint else (
            "PekkaBot" if set(arena.catalog.names) == set(DECK) else "ScriptedBot"
        )
        self.new_game({"opponent": default_opponent, "paused": True})

    def options(self):
        self._options, self._mixtures, self._classic_options = runs_opponents(self.runs_folder)
        if self.checkpoint is not None:
            self._options[self.checkpoint.name] = self.checkpoint
        return self._available()

    def _available(self):
        available = bots() if set(self.arena.catalog.names) == set(DECK) else ("ScriptedBot",)
        return {**self._options, **dict.fromkeys(self._mixtures), **dict.fromkeys(available)}

    def opponent_choices(self, refresh=False):
        available = self.options() if refresh else self._available()
        classic = self._classic_options.copy()
        if self.classic:
            classic.update((self.opponent, "ScriptedBot"))
        if self.checkpoint_classic:
            classic.add(self.checkpoint.name)
        return dict(game_id=self.id, opponents=list(available), classic_opponents=sorted(classic))

    def _load_opponent(self, opponent, path):
        if path is None:
            if opponent == "PekkaBot" and set(self.arena.catalog.names) != set(DECK):
                raise ValueError("PekkaBot requires its bridge-spam deck")
            return self.arena, bots()[opponent]().bind(self.arena.v), None, None
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("version") != CHECKPOINT_VERSION or checkpoint.get("kind") not in POLICY_KINDS:
            raise ValueError("Expected a CRRL policy checkpoint")
        config = Config.from_dict(checkpoint["config"])
        if checkpoint["signature"] != config.signature():
            raise ValueError("Checkpoint policy signature differs from its configuration")
        arena = self.arena
        names = tuple(checkpoint["identity"]["pool_names"])
        if names != arena.catalog.names:
            arena = Arena(1, threads=1, fast_headers=True, catalog=Catalog(names=names))
        try:
            version = observation_version(config)
            identity = arena_identity(arena, config.environment.deck, config.environment.pool, version)
            stored = checkpoint["identity"]
            if (any(stored.get(key) != value for key, value in identity.items() if key != "deal_version")
                    or checkpoint["model_identity"] != identity["model"]):
                raise ValueError("Runtime observation schema or card pool differs from the checkpoint")
            net = make_model(config, *model_inputs(arena, version))
            net.load_state_dict(checkpoint["model"])
            net.to(self.device).eval().requires_grad_(False)
            return arena, None, net, int(checkpoint["update"])
        except BaseException:
            if arena is not self.arena:
                arena.close()
            raise

    def new_game(self, payload):
        opponent = payload.get("opponent", self.opponent)
        seed = payload.get("seed", secrets.randbelow(2**31))
        human = payload.get("human_seat", getattr(self, "human", 0))
        sampling = payload.get("sampling", getattr(self, "sampling", "normal"))
        speed = payload.get("speed", getattr(self, "speed", 1.0))
        paused = payload.get("paused", False)
        options = self.options()
        if not isinstance(opponent, str) or opponent not in options:
            raise RequestError("未知对手")
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise RequestError("种子必须为 0 到 2147483647 的整数")
        if type(human) is not int or human not in (0, 1):
            raise RequestError("席位必须为 0（蓝）或 1（红）")
        if sampling not in SAMPLING:
            raise RequestError("未知采样模式")
        if type(paused) is not bool:
            raise RequestError("paused 必须是布尔值")
        self._check_speed(speed)
        choices = tuple(payload.get(key, "random") for key in ("human_deck", "opponent_deck"))
        if any(key not in ("random", *CLASSIC6) for key in choices):
            raise RequestError("未知经典卡组")

        path = options[opponent]
        if opponent in self._mixtures:
            policies, weights = self._mixtures[opponent]
            rng = np.random.default_rng([seed, 0x5053524F])
            path = policies[int(rng.choice(len(policies), p=weights))]
        # latest.pt and league.pt are replaced atomically by training. Refresh on each new match.
        live_reload = path is not None and path.name == "latest.pt"
        if opponent != self.opponent or live_reload or opponent in self._mixtures:
            arena, bot, net, update = self._load_opponent(opponent, path)
        else:
            arena, bot, net, update = self.arena, self.bot, self.net, self.update
        classic = CLASSIC_CARDS.issubset(arena.catalog.names)
        try:
            if classic:
                pair = list(arena.catalog.classic_plan([seed], seed)[seed])
                for seat, choice in zip((human, 1 - human), choices):
                    if choice != "random":
                        pair[seat] = CLASSIC_DECKS[choice]
            else:
                if "human_deck" in payload or "opponent_deck" in payload:
                    raise RequestError("当前对手的卡池不支持经典卡组选择")
                pair = arena.catalog.decks(seed)
            arena.plan = {seed: tuple(pair)}
            arena.reset([seed])
        except BaseException:
            if arena is not self.arena:
                arena.close()
            raise
        if arena is not self.arena:
            self.arena.close()
            self.arena = arena
            self._card_meta = build_card_meta(arena)
        self.bot, self.net, self.update = bot, net, update
        self.frame_state = initial_frame_state(net, 1, self.device)
        self.human, self.ai = human, 1 - human
        self.classic = classic
        self.deck_choices = choices
        self.decks = tuple(DECK_BY_CARDS.get(frozenset(pair[seat])) for seat in (human, 1 - human))
        if self.checkpoint and self.checkpoint.name == opponent:
            self.checkpoint_classic = classic
        self.seed, self.opponent, self.sampling, self.speed = seed, opponent, sampling, float(speed)
        self.selected_policy = path.name if path is not None else None
        self.id = uuid4().hex
        self.rng = np.random.default_rng([seed, self.ai])
        self.paused = paused
        self.ended = False
        self.result = None
        self.error = None
        self.queue.clear()
        self.action_notice = None
        self.plays = []
        self.trace = []
        self.win = None
        self.win_history = []
        self.inference_ms = None
        self.step_ms = None
        self.frame = visible_frame(self.arena, 0, (0, 0))
        return self.state()

    @staticmethod
    def _check_speed(speed):
        if type(speed) not in (float, int) or speed not in SPEEDS:
            raise RequestError("倍速可选 0.5、1 或 1.5")

    def control(self, payload):
        if set(payload) - {"paused", "speed"} or not payload:
            raise RequestError("请提供 paused 或 speed")
        paused = payload.get("paused", self.paused)
        speed = payload.get("speed", self.speed)
        if type(paused) is not bool:
            raise RequestError("paused 必须是布尔值")
        self._check_speed(speed)
        self.paused, self.speed = paused, float(speed)
        return self.state()

    def action(self, payload):
        if self.ended:
            raise RequestError("对局已结束", 409)
        if "game_id" in payload and payload["game_id"] != self.id:
            raise RequestError("棋盘已切换到新对局", 409)
        slot, col, row = (payload.get(key) for key in ("slot", "col", "row"))
        schema = self.arena.s
        if any(type(value) is not int for value in (slot, col, row)):
            raise RequestError("slot、col、row 必须为整数")
        try:
            action = schema.play(slot, col, row)
        except ValueError as exc:
            raise RequestError("手牌或落点编号超出棋盘范围") from exc
        if len(self.queue) >= self.queue.maxlen:
            raise RequestError("出牌队列已满，请稍候", 409)
        if any(item["slot"] == slot for item in self.queue):
            raise RequestError("该卡槽已在排队中", 409)
        card = self.card(self.frame[2][self.human][2][slot])
        if "card" in payload and payload["card"] != card:
            raise RequestError("手牌已更新，请重新选牌", 409)
        if not self.arena.v.masks[0, self.human, action]:
            raise RequestError("这张牌当前无法在此落点部署", 409)
        cost = int(self.arena.get("hand_cost")[self.human][slot])
        elixir, reserved = self.frame[2][self.human][0], self.frame[2][self.human][1]
        queued_cost = sum(item["cost"] for item in self.queue)
        if (elixir - reserved) / 10000 - queued_cost + 1e-6 < cost:
            raise RequestError("圣水不足，无法连续排队该牌", 409)
        self.queue.append(dict(action=action, slot=slot, col=col, row=row, card=card, cost=cost))
        return dict(accepted=True, game_id=self.id, decision_tick=self.frame[0],
                    action=action, slot=slot, col=col, row=row, state=self.state(known_game=payload.get("game_id")))

    def card(self, index):
        return self.arena.v.vocabulary[index] if index >= 0 else None

    @staticmethod
    def world(seat, x, y):
        return (18000 - x, 32000 - y) if seat == 1 else (x, y)

    def _play_world(self, seat, card, col, row):
        if self._card_meta.get(card, {}).get("tile_size") == 2:
            sx, sy = (col * 1000, (row + 1) * 1000) if seat == 1 else ((col + 1) * 1000, row * 1000)
        else:
            sx, sy = col * 1000 + 500, row * 1000 + 500
        return self.world(seat, sx, sy)

    def step(self):
        if self.paused or self.ended:
            return
        start = perf_counter()
        arena, tick = self.arena, self.frame[0]
        masks = arena.v.masks[0]
        actions = [0, 0]
        human_action = 0
        while self.queue:
            item = self.queue.popleft()
            current_card = self.card(self.frame[2][self.human][2][item["slot"]])
            if current_card == item["card"] and masks[self.human, item["action"]]:
                human_action = item["action"]
                break
            self.notice_id += 1
            self.action_notice = dict(id=self.notice_id, message=f"{item['card']} 排队落点已失效")
        actions[self.human] = human_action
        frame_state = self.frame_state
        if self.bot is not None:
            actions[self.ai] = int(self.bot(arena.raw[self.ai], masks[self.ai], self.rng))
        else:
            before = perf_counter()
            obs = {key: value[self.ai:self.ai + 1]
                   for key, value in arena.observe(*observation_contract(self.net)).items()}
            try:
                decision = model_decision(
                    self.net, obs, self.device, self.rng, self.sampling, frame_state=frame_state,
                )
            except torch.cuda.OutOfMemoryError:
                if self.device.type != "cuda":
                    raise
                LOG.warning("CUDA inference ran out of memory; using CPU inference")
                self.device = torch.device("cpu")
                self.net.to(self.device)
                if frame_state is not None:
                    frame_state = frame_state.to(self.device)
                torch.cuda.empty_cache()
                decision = model_decision(
                    self.net, obs, self.device, self.rng, self.sampling, frame_state=frame_state,
                )
            actions[self.ai], self.win, *memory = decision
            frame_state = memory[0] if memory else None
            self.inference_ms = round((perf_counter() - before) * 1000, 2)
            if self.win is not None and tick % 20 == 0:
                self.win_history.append([tick, self.win])

        if not all(masks[seat, action] for seat, action in enumerate(actions)):
            raise RuntimeError("the game selected an illegal action")
        _, entities, seats = self.frame
        played = []
        for seat, action in enumerate(actions):
            if action:
                slot, col, row = arena.s.decode(action)
                card_name = self.card(seats[seat][2][slot])
                x, y = self._play_world(seat, card_name, col, row)
                played.append(dict(tick=tick, seat=seat, card=card_name, x=x, y=y))
        recorded = [tick, entities, [q[:4] + [a] + q[5:] for q, a in zip(seats, actions)]]
        arena.advance(actions)
        self.frame_state = frame_state
        self.trace.append(recorded)
        self.plays.extend(played)
        self.frame = visible_frame(arena, 0, (0, 0))
        self.ended = bool(arena.boundary()[0])
        if self.ended:
            self.frame_state = initial_frame_state(self.net, 1, self.device)
            self.queue.clear()
            if arena.failed[0]:
                self.result = "error"
                self.error = "引擎提前结束了对局"
                LOG.error("Arena incident: %s", arena.incidents)
            else:
                winner = int(arena.matches[0].getWinner())
                self.result = {0: "blue", 1: "red"}.get(winner, "draw")
        self.step_ms = round((perf_counter() - start) * 1000, 2)

    def _visible_entities(self):
        arena = self.arena
        obs = arena.raw[self.human]
        names = ("id", "kind", "side", "row", "x", "y", "hp", "max_hp", "flags", "target",
                 "deploy_ms", "radius", "time_left_ms", "aim_x", "aim_y")
        indices = [arena.s.entity[name] for name in names]
        entities = []
        for values in arena.s.entities(obs)[:, indices].tolist():
            entity = dict(zip(names, values))
            entity["name"] = self.card(entity.pop("row"))
            if entity["side"] in (0, 1):
                entity["side"] ^= self.human
            entity["x"], entity["y"] = self.world(self.human, entity["x"], entity["y"])
            if entity["aim_x"] >= 0 and entity["aim_y"] >= 0:
                entity["aim_x"], entity["aim_y"] = self.world(
                    self.human, entity["aim_x"], entity["aim_y"],
                )
            entities.append(entity)
        return entities

    def _recent_plays(self, tick):
        arena, human = self.arena, self.human
        own = [play for play in self.plays if play["seat"] == human][-8:]
        columns = [arena.get("enemy_play_" + key)[human] for key in
                   ("card", "ticks", "x", "y", "flags", "point_ticks")]
        public = []
        for card, age, x, y, flags, point_age in zip(*columns):
            if flags & arena.s.play_flags["card_shown"]:
                point = flags & arena.s.play_flags["point_shown"]
                x, y = self.world(human, int(x), int(y)) if point else (None, None)
                public.append(dict(tick=tick - int(age), seat=self.ai, card=self.card(card),
                                   x=x, y=y, point_tick=tick - int(point_age) if point else None))
        return sorted(own + public, key=lambda p: p["tick"])[-8:]

    def state(self, perspective=False, known_game=None):
        arena, human, tick = self.arena, self.human, self.frame[0]
        mask = arena.v.masks[0, human, 1:arena.s.first_ability]
        if self.ended:
            mask = np.zeros_like(mask)
        packed = base64.b64encode(np.packbits(mask, bitorder="little")).decode("ascii")
        sides = []
        for seat, player in enumerate(self.frame[2]):
            towers = {tower: [int(arena.get(f"own_{tower}_{field}")[seat])
                              for field in ("hp", "max_hp")]
                      for tower in ("king", "left", "right")}
            sides.append(dict(crowns=player[5], towers=towers))
        elixir, reserved, hand, next_card, *_ = self.frame[2][human]
        pending = []
        for card, x, y, ticks in zip(*(arena.get("pending_" + k)[human] for k in
                                      ("card", "x", "y", "ticks"))):
            if card >= 0:
                bx, by = self.world(human, int(x), int(y))
                pending.append(dict(card=self.card(card), x=bx, y=by, ticks=int(ticks)))
        remaining = int(arena.get("section_left_ms")[human])
        overtime = bool(arena.get("overtime")[human])
        full_bar = int(arena.get("full_bar_ms")[human])
        queued_items = []
        for item in self.queue:
            qx, qy = self._play_world(human, item["card"], item["col"], item["row"])
            queued_items.append(dict(slot=item["slot"], col=item["col"], row=item["row"],
                                     card=item["card"], cost=item["cost"], x=qx, y=qy))
        state = dict(
            game_id=self.id, tick=tick, remaining_ms=remaining, overtime=overtime,
            elixir_multiplier=round(28000 / full_bar) if full_bar > 0 else 1,
            tiebreak=not self.ended and remaining == 0 and overtime,
            play_open_in_ticks=int(arena.get("play_open_in_ticks")[human]),
            human_seat=human, opponent=self.opponent, update=self.update,
            sampled_policy=self.selected_policy if self.opponent in self._mixtures else None,
            device=str(self.device) if self.net is not None else None,
            rules=arena.v.data_version, deck_title=self.deck_title(),
            human_deck=self.decks[0], opponent_deck=self.decks[1],
            sampling=self.sampling, speed=self.speed,
            paused=self.paused, ended=self.ended, result=self.result, error=self.error, seed=self.seed,
            sides=sides, entities=self._visible_entities(),
            human=dict(elixir=elixir / 10000, reserved=reserved / 10000,
                       hand=[self.card(card) for card in hand],
                       costs=arena.get("hand_cost")[human].tolist(), next_card=self.card(next_card),
                       pending=pending),
            legal_mask=packed, queued=bool(self.queue), queued_items=queued_items,
            action_notice=self.action_notice,
            recent_plays=self._recent_plays(tick),
            step_ms=self.step_ms,
        )
        if known_game != self.id:
            state.update(self.opponent_choices(), card_meta=self._card_meta, deck=list(arena.catalog.names),
                         deck_labels=DECK_LABELS, deck_choices=self.deck_choices)
        if perspective:
            # This public estimate comes from the simulator for every opponent.
            state["ai"] = dict(
                seat=self.ai, win_probability=self.win, win_history=self.win_history.copy(),
                estimated_human_elixir=int(arena.get("enemy_elixir")[self.ai]) / 10000,
                inference_ms=self.inference_ms, plays=self.plays.copy(),
            )
        return state

    def deck_title(self):
        if self.classic:
            return " vs ".join(DECK_LABELS[key] for key in self.decks)
        deck_names = set(self.arena.catalog.names)
        if deck_names == set(CLASSIC_DECKS["xbow"]):
            return "3.0 速弩内战"
        if deck_names == set(DECK):
            return "皮卡槌内战"
        return "镜像对战" if len(deck_names) == 8 else "多卡组对战"

    def replay(self):
        score = {"blue": float(self.ai == 0), "red": float(self.ai == 1), "draw": 0.5}
        return self.seed, dict(
            seed=self.seed, human_seat=self.human, policy_seat=self.ai, opponent=self.opponent,
            checkpoint=self.selected_policy or self.opponent, score=score.get(self.result), fault=self.result == "error",
            in_progress=not self.ended, names=list(self.arena.v.vocabulary),
            title=f"{self.deck_title()} · 玩家对 {self.opponent}", frames=[*self.trace, self.frame],
        )


class GameLoop:
    def __init__(self, *, checkpoint=None, device="cpu", cpu_threads=1, runs_folder=DATA):
        runtime = prepare_runtime()
        from crforge_env import _jvm

        # JPype shuts down the process-wide JVM from the main thread at exit.
        _jvm.start(runtime.install)
        self.commands = Queue()
        self.changed = Condition()
        self.revision = 0
        self.closed = False
        self.ready = Future()
        self.thread = Thread(
            target=self._run, name="pekka-game",
            args=(checkpoint, device, cpu_threads, runs_folder),
        )
        self.thread.start()
        try:
            self.ready.result()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
            self.commands.put(None)
        self.thread.join()

    def call(self, command, *args):
        result = Future()
        with self.changed:
            if self.closed:
                raise RequestError("对战台已关闭", 503)
            self.commands.put((command, args, result))
        return result.result()

    def poll(self, perspective, known_game, since):
        with self.changed:
            if not self.changed.wait_for(
                lambda: self.closed or (known_game, since) != (self.game_id, str(self.revision)), timeout=15
            ):
                return None
        return self.call("state", perspective, known_game)

    def _publish(self, game):
        with self.changed:
            self.game_id = game.id
            self.revision += 1
            self.changed.notify_all()

    def _run(self, checkpoint, device, cpu_threads, runs_folder):
        arena = None
        try:
            if cpu_threads is not None:
                torch.set_num_threads(cpu_threads)
            device = torch.device(device)
            arena = Arena(1, threads=1, fast_headers=True, catalog=Catalog(names=DECK))
            game = Match(arena, checkpoint, device, runs_folder)
        except BaseException as exc:
            try:
                if arena is not None:
                    arena.close()
            finally:
                self.ready.set_exception(exc)
            return
        self._publish(game)
        self.ready.set_result(None)
        handlers = {name: getattr(game, name) for name in
                    ("state", "opponent_choices", "action", "new_game", "control", "replay")}
        deadline = monotonic() + STEP_SECONDS / game.speed
        try:
            while True:
                running = not game.paused and not game.ended
                now = monotonic()
                if running and now >= deadline:
                    try:
                        game.step()
                    except Exception:
                        LOG.exception("Game step failed")
                        game.ended, game.result = True, "error"
                        game.error = "对局推进失败，可重新开局"
                        game.queue.clear()
                    self._publish(game)
                    interval = STEP_SECONDS / game.speed
                    deadline += interval
                    now = monotonic()
                    if deadline <= now:
                        deadline = now + interval
                try:
                    request = self.commands.get(timeout=max(0, deadline - now) if running else None)
                except Empty:
                    continue
                if request is None:
                    return
                name, args, result = request
                before = (game.paused, game.speed)
                try:
                    response = handlers[name](*args)
                    if name in ("new_game", "control", "action"):
                        self._publish(game)
                    if name != "replay":
                        frame = response["state"] if name == "action" else response
                        frame["revision"] = self.revision
                    result.set_result(response)
                except Exception as exc:
                    result.set_exception(exc)
                else:
                    if name == "new_game" or before != (game.paused, game.speed):
                        deadline = monotonic() + STEP_SECONDS / game.speed
        finally:
            game.arena.close()


class PlayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, game, replay_dir=REPLAY_DIR):
        self.game = game
        self.replay_dir = replay_dir
        self.page = Path(__file__).with_name("play.html").read_bytes()
        super().__init__(address, PlayHandler)


class PlayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 30

    def log_message(self, fmt, *args):
        LOG.debug(fmt, *args)

    def _send(self, status, content_type, data, download=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        try:
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json(self, status, payload):
        self._send(status, "application/json; charset=utf-8",
                   json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())

    def _body(self, *, empty_ok=False):
        # Keep the connection reusable only after the whole body has been consumed.
        keep_alive = not self.close_connection
        self.close_connection = True
        if self.headers.get("Transfer-Encoding") is not None or len(self.headers.get_all("Content-Length", [])) > 1:
            raise RequestError("JSON 请求长度无效")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise RequestError("JSON 请求长度无效") from exc
        if size == 0 and empty_ok:
            self.close_connection = not keep_alive
            return {}
        if not 0 < size <= 4096:
            raise RequestError("JSON 请求长度无效", 413 if size > 4096 else 400)
        if self.headers.get_content_type() != "application/json":
            raise RequestError("请求必须使用 application/json", 415)
        data = self.rfile.read(size)
        if len(data) != size:
            raise RequestError("JSON 请求长度无效")
        self.close_connection = not keep_alive
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RequestError("JSON 请求无效") from exc
        if not isinstance(payload, dict):
            raise RequestError("请求必须是 JSON 对象")
        return payload

    def do_GET(self):
        if self.headers.get("Transfer-Encoding") is not None or self.headers.get_all("Content-Length", ["0"]) != ["0"]:
            self.close_connection = True
            self._json(400, {"error": "GET 请求不接受正文"})
            return
        try:
            self._get()
        except RequestError as exc:
            self._json(exc.status, {"error": str(exc)})
        except Exception:
            LOG.exception("Play API failed")
            self._json(500, {"error": "请求失败，请检查服务日志"})

    def _get(self):
        url = urlsplit(self.path)
        if url.path == "/":
            self._send(200, "text/html; charset=utf-8", self.server.page)
        elif url.path == "/api/opponents":
            self._json(200, self.server.game.call("opponent_choices", True))
        elif url.path == "/api/state":
            query = parse_qs(url.query)
            response = self.server.game.poll(query.get("perspective") == ["1"],
                                             query.get("game", [None])[0], query.get("since", [None])[0])
            self._json(200, response)
        elif url.path.startswith("/replays/"):
            filename = url.path.removeprefix("/replays/")
            if REPLAY_FILE.fullmatch(filename):
                try:
                    data = (self.server.replay_dir / filename).read_bytes()
                except FileNotFoundError:
                    pass
                else:
                    self._send(200, "text/html; charset=utf-8", data, download=filename)
                    return
            self._json(404, {"error": "找不到回放"})
        else:
            self._json(404, {"error": "找不到页面"})

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            if path == "/api/export_replay":
                self._body(empty_ok=True)
                seed, trace = self.server.game.call("replay")
                filename = f"human-{seed}-{uuid4().hex}.html"
                self.server.replay_dir.mkdir(parents=True, exist_ok=True)
                write_replay(self.server.replay_dir / filename, trace)
                response = dict(filename=filename, url=f"/replays/{filename}")
            elif path in ("/api/action", "/api/new_game", "/api/control"):
                response = self.server.game.call(path.removeprefix("/api/"),
                                                 self._body(empty_ok=path == "/api/new_game"))
            else:
                self.close_connection = True
                raise RequestError("找不到接口", 404)
        except RequestError as exc:
            self._json(exc.status, {"error": str(exc)})
        except ValueError:
            LOG.exception("Invalid match setup")
            self._json(422, {"error": "无法加载对手或创建新局，请检查服务日志"})
        except Exception:
            LOG.exception("Play API failed")
            self._json(500, {"error": "请求失败，请检查服务日志"})
        else:
            self._json(200, response)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=DATA)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    with GameLoop(checkpoint=args.checkpoint, device=args.device, runs_folder=args.runs_dir) as game:
        with PlayHTTPServer((args.host, args.port), game) as server:
            print(f"CR browser play at http://{args.host}:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
