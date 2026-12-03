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
OBS_VERSION = 3
MIRRORED_ACTION = np.r_[0, (np.arange(2304).reshape(-1, 18)[:, ::-1] + 1).ravel()]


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
        reg = Registry.from_metadata(self.v.metadata["fields"])
        self.own = reg.view(self.v.fields, ["own.plays." + k for k in ("count", *EVENT)])
        fields = ["entity.present", *("entity." + k + ".true" for k in (
            "kind", "side", "row", "x", "y", "hp", "max_hp", "flags",
        ))]
        self.training_entities = reg.view(self.v.fields, fields)
        names = catalog.names
        self.pool_index = {name: self.v.card_id(name) + 1 for name in names}
        self.ids = np.array(list(self.pool_index.values()))
        self.pool_columns = np.full(len(self.v.vocabulary) + 1, -1, int)
        self.pool_columns[self.ids] = np.arange(len(names))
        self.log = np.zeros((self.b, 2, MAX_EVENTS, len(EVENT)), np.int16)
        self.high_water = 0

        backend = os.environ.get("SPLAB_CR_PACKER", "auto")
        if backend not in ("auto", "numpy", "native"):
            raise ValueError(f"unknown observation packer {backend}")
        self.native_packing = _packing is not None and backend != "numpy"
        if backend == "native" and not self.native_packing:
            raise RuntimeError("native packer unavailable; build the C++ extension")
        self.entity_columns = np.asarray(self.indices, dtype=np.intp)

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
        self.last_public = np.full((self.b, len(self.ids)), -1, int)
        self.matches = [self.v._env.env(i).battle().getMatch() for i in range(self.games)]
        self.log.fill(0)
        self.high_water = 0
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
        return np.where(self.flips, MIRRORED_ACTION[flat], flat) if self.flips.any() else flat

    def available_elixir(self):
        return (self.get("elixir") - self.get("elixir_reserved")) / 10000.0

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
        if self.native_packing:
            own = self.own["own.plays.count"].reshape(-1)
            enemy = self.get("enemy_play_count").reshape(-1)
            _packing.history(
                tick,
                0,
                own,
                tuple(self.own["own.plays." + k].reshape(self.b, -1) for k in EVENT),
                self.log,
                self.pool_columns,
                self.last_public,
            )
            _packing.history(
                tick,
                1,
                enemy,
                tuple(self.get("enemy_play_" + k) for k in EVENT),
                self.log,
                self.pool_columns,
                self.last_public,
            )
            count = np.column_stack((own, enemy))
            events = self.log[:, :, : max(1, int(count.max()))].copy()
            gap = np.where(
                self.last_public < 0, -1, np.minimum(enemy[:, None] - 1 - self.last_public, 4)
            )
            return events, count, gap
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
                records[:, 1] = tick[b] - records[:, 1]
                records[:, 5] = np.where(records[:, 5] < 0, -1, tick[b] - records[:, 5])
                self.log[b, side, idx[b, r]] = records
        count = np.stack(all_counts, axis=1)
        n = max(1, int(count.max()))
        events = self.log[:, :, :n].copy()
        # Last publicly observed play of each card, and the number of following plays.
        # After four subsequent plays a base card could be back in hand.
        # New public plays may share an ID in the recent window. Keep their latest index.
        cols = self.pool_columns[records[:, 0]] if len(b) else np.empty(0, int)
        known = cols >= 0
        np.maximum.at(self.last_public, (b[known], cols[known]), idx[b[known], r[known]])
        last = self.last_public
        gap = np.where(last < 0, -1, np.minimum(count[:, 1, None] - 1 - last, 4))
        return events, count, gap

    def observe(self):
        tick = self.get("tick")
        events, count, gap = self.history(tick)
        hand = self.get("hand_card") + 1
        cards = np.column_stack(
            [hand, self.get("next_card") + 1, np.sort(self.get("deck") + 1, axis=-1)]
        )
        headers = np.column_stack([self.get(k) for k in BASE]).astype(np.float32)
        headers /= np.array([6200, 100000, 100000, 100000, 3, 3, 1, 180000, 90, 2000])
        hp = self.tower_hp()
        pending = np.stack([self.get("pending_" + k) for k in ("card", "x", "y", "ticks")], axis=-1)
        pending[pending[:, :, 0] < 0] = [-1, 0, 0, 0]
        pending = pending.astype(np.float32)
        pending[:, :, 0] += 1
        pending /= np.array([len(self.v.vocabulary), 18000, 32000, 20])
        flipped = np.flatnonzero(self.flips)
        if len(flipped):
            # Swap the two HP/max-HP ratios together for both players.
            hp[flipped] = hp[flipped][:, [0, 2, 1, 3, 5, 4]]
            present = pending[flipped, :, 0] > 0
            pending[flipped, :, 1] = np.where(present, 1 - pending[flipped, :, 1], 0)
            x = events[flipped, :, :, 2]
            events[flipped, :, :, 2] = np.where((events[flipped, :, :, 4] & 2) != 0, 18000 - x, x)
        scalars = np.column_stack(
            [
                headers,
                hp,
                self.get("hand_cost") / 10,
                self.get("hand_pending"),
                pending.reshape(self.b, -1),
                gap / 4,
            ]
        )
        # The pinned LadderEnv maintains one public ElixirCount for each enemy.
        # It uses the match clock and visible plays, never the enemy's own bar
        # or reservations. The engine's opening amount here is six elixir.
        estimate = headers[:, 3]
        scalars = np.column_stack(
            (scalars, estimate, headers[:, 1] - headers[:, 2] - estimate, gap >= 0)
        )
        cnt = self.get("entity_count")
        raw = self.raw[:, self.s.header_ints :].reshape(
            self.b, self.s.max_entities, self.s.entity_ints
        )
        if self.native_packing:
            ent = np.zeros((self.b, 96, len(ENTITY)), np.int16)
            overflow = np.zeros((self.b, 2, 32, 18), np.uint8)
            self.overflow += _packing.entities(
                raw, cnt, self.flips, self.entity_columns, self.s.entity["target"], ent, overflow
            )
        else:
            ent, overflow = self.numpy_entities(raw, cnt, flipped)
        self.native_overflow += int(self.get("entity_overflow").sum())
        masks = self.v.masks[:, :, 1:2305].reshape(self.b, 4, 32, 18)
        if len(flipped):
            if not self.native_packing:
                overflow[flipped] = overflow[flipped, :, :, ::-1]
            masks = masks.copy()
            masks[flipped] = masks[flipped, :, :, ::-1]
        observation = dict(
            ent=ent,
            overflow=overflow,
            events=events,
            count=count.astype(np.int16),
            cards=cards.astype(np.int16),
            scalars=scalars.astype(np.float16),
            mask=np.packbits(masks.reshape(self.b, -1), axis=-1, bitorder="little"),
        )
        observation.update(self.public_cycles(events, count))
        return observation

    def public_cycles(self, events, count):
        # The newest plays are exactly the tail of the fixed deck's queue. Reading
        # that tail from our own public log also handles more than one play per read.
        own = np.zeros((self.b, 3), dtype=np.int16)
        own_cards = self.own["own.plays.card"].reshape(self.b, -1)
        own[:] = own_cards[:, :3][:, ::-1] + 1
        # Hidden plays can reveal out of order. Select the last four shown card IDs
        # by play order from the public log, left-padding missing positions with zero.
        shown_flag = self.s.play_flags["card_shown"]
        if self.native_packing and count.dtype == np.int32 and hasattr(_packing, "public_cycles"):
            enemy = np.empty((self.b, 4), dtype=np.int16)
            _packing.public_cycles(events, count, shown_flag, enemy)
            return dict(own_known_queue=own, enemy_pub_queue=enemy)
        enemy = np.zeros((self.b, 4), dtype=np.int16)
        card = events[:, 1, :, 0]
        if card.shape[1]:
            order = np.arange(card.shape[1])
            shown = ((card > 0) & (order < count[:, 1, None])
                     & ((events[:, 1, :, 4] & shown_flag) != 0))
            recent = np.sort(np.where(shown, order, -1), axis=1)[:, -4:]
            enemy[:, -recent.shape[1]:] = np.where(
                recent >= 0, card[self.rows[:, None], recent], 0,
            )
        return dict(own_known_queue=own, enemy_pub_queue=enemy)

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
            np.add.at(
                overflow,
                (
                    br,
                    z[:, e["side"]].clip(0, 1),
                    (z[:, e["y"]] // 1000).clip(0, 31),
                    (z[:, e["x"]] // 1000).clip(0, 17),
                ),
                1,
            )
            self.overflow += len(br)
        return ent, overflow

    def close(self):
        self.v.close()
