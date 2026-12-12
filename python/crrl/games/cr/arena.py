"""Visible seat observations. Only the rollout boundary reads the referee's verdict."""

from dataclasses import asdict
import os

import numpy as np
from .runtime import prepare_runtime

try:
    from . import _packing
except ImportError:
    _packing = None


ENTITY = (
    "row",
    "kind",
    "side",
    "x",
    "y",
    "dx",
    "dy",
    "hp",
    "max_hp",
    "flags",
    "deploy_ms",
    "target_x",
    "target_y",
    "state",
    "attack_ms",
    "shield",
    "aim_x",
    "aim_y",
    "radius",
)
EVENT = ("card", "ticks", "x", "y", "flags", "point_ticks", "kind")
MAX_EVENTS = 384
DECISION_TICKS = 5
DECISION_SECONDS = DECISION_TICKS / 20
HP = tuple(f"{side}_{tower}_hp" for side in ("own", "enemy") for tower in ("king", "left", "right"))
BASE = (
    "tick",
    "elixir",
    "elixir_reserved",
    "enemy_elixir",
    "crowns",
    "crowns_enemy",
    "overtime",
    "section_left_ms",
    "play_open_in_ticks",
    "hand_refill_ms",
)
OBS_VERSION = 4
GAME_SCALARS = len(BASE) + len(HP) + 1
V5_OBS_VERSION = 5
V5_FEATURE_REVISION = 2
V5_EVENTS = 64
V5_DYNAMIC = ("speed_percent", "hit_speed_percent", "buff_count", "buff_0", "buff_1", "buff_2")
V5_TIMERS = ("deploy_ms", "attack_ms", "time_left_ms", "load_ms", "buff_ms_0", "buff_ms_1", "buff_ms_2")
V5_ENTITY = ENTITY + V5_DYNAMIC
V5_SCALARS = len(BASE) - 1 + len(HP) + 2
CAP_ELIXIR = 99900


def packing_backend():
    backend = os.environ.get("CRRL_CR_PACKER", "auto")
    if backend not in ("auto", "numpy", "native"):
        raise ValueError(f"unknown observation packer {backend}")
    if _packing is not None and backend != "numpy":
        if not hasattr(_packing, "pack_v5"):
            raise RuntimeError("outdated CR packer; rebuild with bash scripts/build.sh")
        return "native"
    if backend == "native":
        raise RuntimeError("native packer unavailable; build the C++ extension")
    return "numpy"


def pending_cells(xy, card):
    x = (xy[..., 0] // 1000).clip(0, 17)
    y = (xy[..., 1] // 1000).clip(0, 31)
    return np.where(card > 0, 18 * y + x, 32 * 18).astype(np.int16)


def v5_elixir_rate(full_bar_ms):
    rates = np.select([full_bar_ms == 28000, full_bar_ms == 14000, full_bar_ms == 9300], [1, 2, 3])
    if np.any(rates == 0):
        raise ValueError(f"Unknown crforge full_bar_ms: {np.unique(full_bar_ms[rates == 0])}")
    return rates


def seat_flips(seeds, training_seed):
    return np.concatenate(
        [
            np.random.default_rng([0xF11F, training_seed, int(s)]).integers(2, size=2).astype(bool)
            for s in seeds
        ]
    )


class Arena:
    def __init__(
        self, games, threads=8, *, catalog, fast_headers=True, fault_bundles=None,
    ):
        runtime = prepare_runtime()
        from crforge_env import LadderConfig, VectorBattle
        from crforge_env.fields import Registry

        self.games = games
        self.catalog = catalog
        self.plan = {}
        self.flip_seed = None
        self.flips = np.zeros(games * 2, bool)
        self.v = VectorBattle(
            games,
            min(games, threads),
            fields=True,
            install=str(runtime.install),
            tables=str(runtime.tables),
            config=LadderConfig(
                decision_ticks=DECISION_TICKS,
                level=11,
                tower_level=11,
                arena="Arena_L1",
                fault_bundles=fault_bundles,
            ),
        )
        if (
            self.v.data_version != "16.635.8"
            or self.v.content_sha != "062a11e0500c03cc041f123413b1ef1846b539a4"
        ):
            raise ValueError("incompatible CR data")
        self.s = self.v.schema
        self.b = games * 2
        self.rows = np.arange(self.b)
        self.raw = self.v.observations.reshape(self.b, -1)
        self.indices = [self.s.entity[k] for k in ENTITY]
        self.header = {k: np.array(v) for k, v in self.s.header.items()}
        self.header_views = {}
        if fast_headers:
            for name, h in self.header.items():
                if len(h) == 1:
                    self.header_views[name] = self.raw[:, h[0]]
                elif (np.diff(h) == h[1] - h[0]).all() and h[1] > h[0]:
                    self.header_views[name] = self.raw[:, h[0] : h[-1] + 1 : h[1] - h[0]]
        reg = self.registry = Registry.from_metadata(self.v.metadata["fields"])
        self.own = reg.view(self.v.fields, ["own.plays." + k for k in ("count", *EVENT)])
        fields = ["entity.present", *("entity." + k + ".true" for k in (
            "kind", "side", "row", "x", "y", "hp", "max_hp", "flags",
        ))]
        self.training_entities = reg.view(self.v.fields, fields)
        names = catalog.names
        self.pool_index = {name: self.v.card_id(name) + 1 for name in names}
        self.boundary_snap = np.zeros(len(self.v.vocabulary) + 1, dtype=bool)
        snapped_ids = [card_id for name, card_id in self.pool_index.items() if name in catalog.boundary_snapped_cards]
        self.boundary_snap[snapped_ids] = True
        self.audited_ids = np.array(sorted(self.v.card_id(name) + 1 for name in catalog.audited_names))
        self.log = np.zeros((self.b, 2, MAX_EVENTS, len(EVENT)), np.int16)

        self.native_packing = packing_backend() == "native"
        self.entity_columns = np.asarray(self.indices, dtype=np.intp)
        self.v5_columns = np.asarray([self.s.entity[k] for k in V5_ENTITY + V5_TIMERS], dtype=np.intp)
        self.v5_cost = np.array([0, *(catalog.public_unit_cost.get(n, 0) for n in self.v.vocabulary)], np.int32)

    def get(self, k):
        if k in self.header_views:
            return self.header_views[k]
        h = self.header[k]
        return self.raw[:, h[0]] if len(h) == 1 else self.raw[:, h]

    def reset(self, seeds):
        if self.flip_seed is not None:
            self.flips = seat_flips(seeds, self.flip_seed)
        else:
            self.flips.fill(False)
        pairs = [
            self.plan[int(seed)] if int(seed) in self.plan else self.catalog.decks(seed)
            for seed in seeds
        ]
        left, right = zip(*pairs)
        if self.catalog.forbidden and any(
            all(card in deck for card in self.catalog.forbidden)
            for pair in pairs
            for deck in pair
        ):
            raise ValueError("forbidden card pair in reset plan")
        self.v.reset(list(map(int, seeds)), left, right)
        actual = self.get("deck").reshape(self.games, 2, 8) + 1
        expected = np.array(
            [[[self.pool_index[c] for c in deck] for deck in pair] for pair in pairs]
        )
        if not np.array_equal(np.sort(actual, -1), np.sort(expected, -1)):
            raise RuntimeError("engine deck mismatch")
        self.dealt = actual.copy()
        self.matches = [self.v._env.env(i).battle().getMatch() for i in range(self.games)]
        self.log.fill(0)
        self.failed = np.zeros(self.games, bool)
        self.completed = np.zeros(self.games, bool)
        self.episode_seeds = list(map(int, seeds))
        self.incidents = []
        self.unmodelled = np.zeros(self.games, bool)
        self.fault = np.zeros(self.games, bool)
        self.cut = np.zeros(self.games, bool)
        self.overflow = 0
        self.native_overflow = 0

    def boundary(self):
        return np.array([m.isEnded() for m in self.matches]) | self.completed | self.failed

    def native_actions(self, actions):
        flat = np.asarray(actions).reshape(-1)
        rows = np.flatnonzero(self.flips & (flat > 0))
        if not len(rows):
            return flat
        mirrored = flat.copy()
        slots = (flat[rows] - 1) // 576
        col = (flat[rows] - 1) % 18
        shift = self.mirror_shift(rows)[np.arange(len(rows)), slots]
        mirrored[rows] += (17 - col + shift) % 18 - col
        return mirrored

    def mirror_shift(self, rows):
        # Even footprints snap to a tile boundary. The two native seats anchor
        # on opposite sides of that boundary. The wrapped edge is always illegal.
        boundary = self.boundary_snap[self.get("hand_card")[rows] + 1]
        return boundary * ((rows % 2) * 2 - 1)[:, None]

    def available_elixir(self):
        return (self.get("elixir") - self.get("elixir_reserved")) / 10000.0

    def at_cap(self):
        return self.get("elixir") - self.get("elixir_reserved") >= CAP_ELIXIR

    def tower_hp(self):
        return np.column_stack(
            [self.get(k) / np.maximum(self.get(k.replace("_hp", "_max_hp")), 1) for k in HP]
        )

    def advance(self, actions):
        self.v.actions[:] = self.native_actions(actions).reshape(-1, 2)
        self.v.step()
        flags = self.v.infos
        refused = flags[:, self.s.info["not_modelled"]] != 0
        newly_bad = (~self.completed & ~self.failed) & (
            refused
            | (flags[:, self.s.info["fault"]] != 0)
            | (flags[:, self.s.info["truncated"]] != 0)
        )
        for i in np.flatnonzero(newly_bad):
            fault = self.v.fault(i)
            self.incidents.append(
                dict(
                    seed=self.episode_seeds[i],
                    decks=[
                        [self.v.vocabulary[int(k) - 1] for k in hand] for hand in self.dealt[i]
                    ],
                    tick=int(flags[i, self.s.info["tick"]]),
                    not_modelled=bool(refused[i]),
                    fault=asdict(fault) if fault else None,
                )
            )
        self.unmodelled |= refused & ~self.completed
        self.fault |= (~self.completed) & (flags[:, self.s.info["fault"]] != 0)
        self.cut |= (~self.completed) & (flags[:, self.s.info["truncated"]] != 0)
        self.failed |= self.fault | self.cut | self.unmodelled
        self.completed |= self.v.dones.astype(bool)

    def history(self, tick):
        shown = self.s.play_flags["card_shown"]
        if self.native_packing:
            own = self.own["own.plays.count"].reshape(-1)
            enemy = self.get("enemy_play_count").reshape(-1)
            _packing.history(
                tick,
                0,
                shown,
                own,
                tuple(self.own["own.plays." + k].reshape(self.b, -1) for k in EVENT),
                self.log,
            )
            _packing.history(
                tick,
                1,
                shown,
                enemy,
                tuple(self.get("enemy_play_" + k) for k in EVENT),
                self.log,
            )
            count = np.column_stack((own, enemy))
            events = self.log[:, :, : max(1, int(count.max()))].copy()
            return events, count
        all_counts = []
        for side in (0, 1):

            def read(k):
                if side:
                    return self.get("enemy_play_" + k)
                return self.own["own.plays." + k].reshape(self.b, -1)

            count = read("count").reshape(-1)
            if count.max() > MAX_EVENTS:
                raise RuntimeError("public log capacity exceeded")
            all_counts.append(count)
            idx = count[:, None] - 1 - np.arange(8)
            b, r = np.nonzero(idx >= 0)
            if len(b):
                records = np.stack([read(k)[b, r] for k in EVENT], axis=-1)
                records[:, 0] += 1
                if side:
                    records[(records[:, 4] & shown) == 0, 0] = 0
                records[:, 1] = tick[b] - records[:, 1]
                records[:, 5] = np.where(records[:, 5] < 0, -1, tick[b] - records[:, 5])
                self.log[b, side, idx[b, r]] = records
        count = np.stack(all_counts, axis=1)
        n = max(1, int(count.max()))
        events = self.log[:, :, :n].copy()
        return events, count

    def observe(self, version=OBS_VERSION, enemy_elixir=True, include_events=True, *, history=None, entity_rows=False):
        tick = self.get("tick")
        events, count = self.history(tick) if history is None else history
        headers = np.column_stack([self.get(k) for k in BASE]).astype(np.float32)
        headers /= np.array([6200, 100000, 100000, 100000, 3, 3, 1, 180000, 90, 2000])
        hp = self.tower_hp()
        pending = np.stack([self.get("pending_" + k) for k in ("card", "x", "y", "ticks")], axis=-1)
        pending[pending[:, :, 0] < 0] = [-1, 0, 0, 0]
        pending_card = (pending[..., 0] + 1).astype(np.int16)
        pending = pending[..., 1:]
        pending_scale = np.array([18000, 32000, 20], np.float32)
        pending_state = pending.astype(np.float32) / pending_scale
        flipped = np.flatnonzero(self.flips)
        if len(flipped):
            events = events.copy()
            # Swap the two HP/max-HP ratios together for both players.
            hp[flipped] = hp[flipped][:, [0, 2, 1, 3, 5, 4]]
            present = pending_card[flipped] > 0
            pending[flipped, :, 0] = np.where(present, 18000 - pending[flipped, :, 0], 0)
            pending_state[flipped, :, 0] = np.where(present, 1 - pending_state[flipped, :, 0], 0)
            x = events[flipped, :, :, 2]
            events[flipped, :, :, 2] = np.where((events[flipped, :, :, 4] & 2) != 0, 18000 - x, x)
        # The opposing bar is crforge's estimate from visible plays and the clock.
        if version == OBS_VERSION:
            scalars = np.column_stack((headers, hp, headers[:, 1] - headers[:, 2] - headers[:, 3]))
        elif version == V5_OBS_VERSION:
            bar_ms = self.get("full_bar_ms")
            common = np.delete(headers, 3, axis=1)
            scalars = np.column_stack((common, hp, v5_elixir_rate(bar_ms) / 3, bar_ms / 28000))
            if enemy_elixir:
                scalars = np.column_stack((scalars, headers[:, 3]))
        else:
            raise ValueError(f"Unknown CR observation version {version}")
        cnt = self.get("entity_count")
        raw = self.raw[:, self.s.header_ints :].reshape(
            self.b, self.s.max_entities, self.s.entity_ints
        )
        if version == V5_OBS_VERSION:
            m = max(1, int(cnt.max()))
            packed_v5 = self.pack_v5(raw[:, :m], cnt, raw[:, :m, self.s.entity["target"]] >= 0,
                                     columns=self.v5_columns, entity_rows=entity_rows)
            v5, source_rows = packed_v5 if entity_rows else (packed_v5, None)
            ent, overflow = v5["ent"], v5["overflow"]
            self.overflow += int(np.maximum(cnt - 96, 0).sum())
        elif self.native_packing:
            ent = np.zeros((self.b, 96, len(ENTITY)), np.int16)
            overflow = np.zeros((self.b, 2, 32, 18), np.uint8)
            self.overflow += _packing.entities(
                raw, cnt, self.flips, self.entity_columns, self.s.entity["target"], ent, overflow
            )
        else:
            ent, overflow = self.numpy_entities(raw, cnt, flipped)
        self.native_overflow += int(self.get("entity_overflow").sum())
        masks = self.v.masks[:, :, 1:2305].reshape(self.b, 4, 32, 18)
        if self.native_packing and len(flipped):
            packed, playable = _packing.masks(masks, self.flips, self.boundary_snap[self.get("hand_card") + 1])
            cards = self.public_cards(events, count, playable)
            packed[cards["hand_to_deck"] < 0] = 0
        else:
            if len(flipped):
                masks = masks.copy()
                reflected = (17 - np.arange(18) + self.mirror_shift(flipped)[..., None, None]) % 18
                masks[flipped] = np.take_along_axis(masks[flipped], reflected, axis=-1)
            cards = self.public_cards(events, count, masks.any(axis=(2, 3)))
            masks = masks & (cards["hand_to_deck"] >= 0)[..., None, None]
            packed = np.packbits(masks.reshape(self.b, -1), axis=-1, bitorder="little")
        observation = dict(
            ent=ent,
            overflow=overflow,
            events=events,
            count=count.astype(np.int16),
            pending_card=pending_card,
            pending_state=pending_state.astype(np.float16),
            scalars=scalars.astype(np.float16),
            mask=packed.reshape(self.b, -1),
        )
        observation.update(cards)
        if version == V5_OBS_VERSION:
            observation.update(v5)
            observation["pending_cell"] = pending_cells(pending[..., :2], pending_card)
            observation["tick"] = tick.astype(np.int16)
            if include_events:
                observation["events"], observation["count"] = self.recent_v5(events, count)
            else:
                del observation["events"], observation["count"]
        return (observation, source_rows) if entity_rows else observation

    def recent_v5(self, events, count):
        # Include only records present in the current seat log. Each frame owns its snapshot,
        # including the current revelation of delayed card names and landing points.
        n = events.shape[2]
        flat = events.reshape(self.b, 2 * n, len(EVENT))
        valid = (np.arange(n) < count[..., None]).reshape(self.b, -1)
        keys = np.where(valid, flat[..., 1], np.iinfo(np.int32).min)
        order = np.argsort(keys, axis=1, kind="stable")[:, -V5_EVENTS:]
        size = order.shape[1]
        selected = order[:, ::-1]
        # Retain the last window, but encode it in chronological order and pad on the right.
        lengths = np.minimum(count.sum(1), V5_EVENTS).astype(np.int16)
        slots = np.arange(V5_EVENTS)[None, :]
        ids = selected[self.rows[:, None], (lengths[:, None] - 1 - slots).clip(0, size - 1)]
        out = np.zeros((self.b, 1, V5_EVENTS, len(EVENT) + 1), np.int16)
        out[:, 0, :, :-1] = flat[self.rows[:, None], ids]
        out[:, 0, :, -1] = ids // n
        out[:, 0][slots >= lengths[:, None]] = 0
        return out, lengths[:, None]

    def entity_types(self, kind, flags):
        character = kind == self.s.kinds["character"]
        building = (kind == self.s.kinds.get("building", -1)) | (character & ((flags & self.s.flags["building"]) != 0))
        return character, building

    def native_v5(self, fields, counts, target, *, privileged=False, entity_rows=False):
        """For the Critic, counts is a sparse presence table and target contains raw IDs."""
        kinds = self.s.kinds
        schema = (kinds["tower"], kinds["character"], kinds.get("building", -1),
                  kinds["area"], kinds["projectile"], self.s.flags["building"])
        ent = np.zeros((self.b, 96, len(V5_ENTITY) + 1), np.int16)
        timers = np.zeros((self.b, 96, len(V5_TIMERS)), np.int32)
        overflow = np.zeros((self.b, 2, 32, 18), np.uint8)
        ids = np.full((self.b, 96), -1, np.int16) if entity_rows else None
        _packing.pack_v5(fields, counts, target, self.flips, self.v5_cost, schema, privileged,
                         ent, timers, overflow, ids)
        result = dict(ent=ent, timers=timers, overflow=overflow)
        return (result, ids) if entity_rows else result

    def pack_v5(self, data, counts, target, *, columns=None, entity_rows=False):
        """Order on publicly expressible properties before applying the seat's horizontal flip."""
        counts = np.ascontiguousarray(counts, dtype=np.int32)
        if self.native_packing:
            indices = range(data.shape[-1]) if columns is None else columns
            fields = tuple(data[..., i] for i in indices)
            return self.native_v5(fields, counts, target, entity_rows=entity_rows)
        width = data.shape[1]
        data = data.copy() if columns is None else data[..., columns]
        data[..., 11:13] = np.where(target[..., None], data[..., 11:13], 0)
        aim = (data[..., 1] == self.s.kinds["projectile"]) & (data[..., 16] != -1)
        data[..., 16:18] = np.where(aim[..., None], data[..., 16:18], -1)
        kind, maximum = (data[..., V5_ENTITY.index(k)] for k in ("kind", "max_hp"))
        cost = self.v5_cost[data[..., 0] + 1]
        flags = data[..., V5_ENTITY.index("flags")]
        troop, building = self.entity_types(kind, flags)
        priority = np.select(
            (kind == self.s.kinds["tower"], building | (troop & ((cost >= 3000) | (maximum >= 700))),
             troop | (kind == self.s.kinds["area"]),
             kind == self.s.kinds["projectile"]),
            (0, 1, 2, 3), default=4,
        )
        keys = np.concatenate((priority[..., None], -cost[..., None], -maximum.clip(min=0)[..., None],
                               data, target[..., None]), axis=-1, dtype=np.int32)
        invalid = np.arange(width) >= counts[:, None]
        order = np.lexsort((*np.moveaxis(keys, -1, 0)[::-1], invalid), axis=1)

        rows = self.rows[:, None]
        order96 = order[:, :96]
        present = order96 < counts[:, None]
        selected = data[rows, order96]
        valid_target = target[rows, order96] & present
        order_ids = np.full((self.b, 96), -1, np.int16) if entity_rows else None
        if entity_rows:
            upto = min(49, width)
            ordered_keys = keys[rows, order[:, :upto]]
            ties = (ordered_keys[:, 1:] == ordered_keys[:, :-1]).all(-1) & present[:, 1:upto]
            ambiguous = np.zeros_like(present)
            ambiguous[:, 1:upto] |= ties
            ambiguous[:, :upto - 1] |= ties
            order_ids[:, :order96.shape[1]] = np.where(present & ~ambiguous, order96, -1)
        selected[..., 0] += 1
        selected[..., 11:13] = np.where(valid_target[..., None], selected[..., 11:13], 0)
        aim = (selected[..., 1] == self.s.kinds["projectile"]) & (selected[..., 16] != -1)
        flip = self.flips[:, None]
        for j, show in ((3, present), (11, valid_target), (16, aim)):
            selected[..., j] = np.where(flip & show, 18000 - selected[..., j], selected[..., j])
        selected[..., 5] = np.where(flip, -selected[..., 5], selected[..., 5])
        selected[~present] = 0
        size = order96.shape[1]
        ent = np.zeros((self.b, 96, len(V5_ENTITY) + 1), np.int16)
        timers = np.zeros((self.b, 96, len(V5_TIMERS)), np.int32)
        timers[:, :size] = selected[..., len(V5_ENTITY):]
        packed = selected[..., :len(V5_ENTITY)]
        packed[..., [10, 14]] = 0  # These timers are carried as int32 above.
        ent[:, :size, :-1] = packed.clip(-32768, 32767)
        ent[:, :size, 9] = packed[..., 9].astype(np.uint16).view(np.int16)
        ent[:, :size, -1] = present
        overflow = np.zeros((self.b, 2, 32, 18), np.uint8)
        if width > 96:
            omitted = order[:, 96:]
            batch, slot = np.nonzero(omitted < counts[:, None])
            z = data[batch, omitted[batch, slot]]
            x = np.where(self.flips[batch], 18000 - z[:, 3], z[:, 3])
            np.add.at(overflow, (batch, z[:, 2].clip(0, 1), (z[:, 4] // 1000).clip(0, 31),
                                 (x // 1000).clip(0, 17)), 1)
        result = dict(ent=ent, timers=timers, overflow=overflow)
        return (result, order_ids) if entity_rows else result

    def public_cards(self, events, count, playable):
        hand = self.get("hand_card") + 1
        own = np.sort(self.get("deck") + 1, axis=1).astype(np.int16)
        in_slot = (hand[:, :, None] == own[:, None, :]) & (hand[:, :, None] > 0)
        hand_to_deck = np.where(in_slot.any(axis=2), in_slot.argmax(axis=2), -1).astype(np.int8)
        own_plays = self.own["own.plays.card"].reshape(self.b, -1)
        tail = own[:, :, None] == (own_plays[:, None, :3][:, :, ::-1] + 1)
        own_state = np.concatenate((
            in_slot.any(axis=1)[..., None],
            (own == (self.get("next_card") + 1)[:, None])[..., None],
            tail,
            (in_slot * self.get("hand_cost")[..., None]).sum(axis=1)[..., None] / 10,
            (in_slot & self.get("hand_pending")[..., None].astype(bool)).any(axis=1)[..., None],
            (in_slot & playable[..., None]).any(axis=1)[..., None],
        ), axis=-1)

        # The permanent seen set can include a card that revealed out of play order.
        raw_seen = self.get("enemy_seen") + 1
        enemy = np.sort(np.where(raw_seen > 0, raw_seen, len(self.v.vocabulary) + 1), axis=1)
        enemy = np.where(enemy <= len(self.v.vocabulary), enemy, 0).astype(np.int16)
        shown_flag = self.s.play_flags["card_shown"]
        if self.native_packing:
            last_shown = np.empty((self.b, 4), dtype=np.int16)
            _packing.public_cycles(events, count, shown_flag, last_shown)
        else:
            card = events[:, 1, :, 0]
            order = np.arange(card.shape[1])
            shown = ((card > 0) & (order < count[:, 1, None])
                     & ((events[:, 1, :, 4] & shown_flag) != 0))
            last = np.sort(np.where(shown, order, -1), axis=1)[:, -4:]
            last_shown = np.zeros((self.b, 4), dtype=np.int16)
            last_shown[:, -last.shape[1]:] = np.where(
                last >= 0, card[self.rows[:, None], last], 0,
            )
        recent = self.get("enemy_play_card")[:, :4] + 1
        flags = self.get("enemy_play_flags")[:, :4]
        match = ((enemy[..., None] == recent[:, None, :]) & (recent[:, None, :] > 0)
                 & ((flags[:, None, :] & shown_flag) != 0)
                 & (np.arange(4) < count[:, 1, None, None]))
        gap = np.where(match, np.arange(4), 4).min(axis=-1)
        visible = enemy > 0
        ranks = ((enemy[..., None] == last_shown[:, None, :]) << np.arange(4))
        return dict(own_deck=own, own_deck_state=own_state.astype(np.float16),
                    hand_to_deck=hand_to_deck, enemy_revealed=enemy,
                    enemy_gap=np.where(visible, gap, 0).astype(np.uint8),
                    enemy_recent=np.where(visible, ranks.sum(axis=-1), 0).astype(np.uint8))

    def numpy_entities(self, raw, cnt, flipped):
        # Sort by public properties only, pad last. Keep all overflow positions in the grid.
        m = max(1, int(cnt.max()))
        raw = raw[:, :m]
        valid = np.arange(m)[None, :] < cnt[:, None]
        e = self.s.entity
        # Tie-break with all visible input attributes; never use engine object IDs.
        keys = [raw[:, :, e[k]] for k in reversed(ENTITY)]
        order = np.lexsort((*keys, ~valid), axis=1)
        b = self.rows[:, None]
        selected = raw[b, order[:, :96]]
        nv = valid[b, order[:, :96]]
        data = selected[:, :, self.indices].copy()
        data[:, :, 0] += 1
        if len(flipped):
            for field, shown in (
                ("x", nv[flipped]),
                ("target_x", selected[flipped, :, e["target"]] >= 0),
                (
                    "aim_x",
                    (selected[flipped, :, e["kind"]] == 3)
                    & (selected[flipped, :, e["aim_x"]] != -1),
                ),
            ):
                j = ENTITY.index(field)
                x = data[flipped, :, j]
                data[flipped, :, j] = np.where(shown, 18000 - x, x)
            data[flipped, :, ENTITY.index("dx")] *= -1
        data[~nv] = 0
        ent = np.zeros((self.b, 96, len(ENTITY)), np.int16)
        ent[:, : data.shape[1]] = np.clip(data, -32768, 32767)
        flag = ENTITY.index("flags")
        ent[:, : data.shape[1], flag] = data[:, :, flag].astype(np.uint16).view(np.int16)
        overflow = np.zeros((self.b, 2, 32, 18), np.uint8)
        if m > 96:
            br, ii = np.nonzero(valid[b, order[:, 96:]])
            z = raw[br, order[br, ii + 96]]
            x = np.where(self.flips[br], 18000 - z[:, e["x"]], z[:, e["x"]])
            np.add.at(
                overflow,
                (
                    br,
                    z[:, e["side"]].clip(0, 1),
                    (z[:, e["y"]] // 1000).clip(0, 31),
                    (x // 1000).clip(0, 17),
                ),
                1,
            )
            self.overflow += len(br)
        return ent, overflow

    def close(self):
        self.v.close()
