"""Vectorized CR sessions. crforge owns the native worker threads."""

from dataclasses import dataclass

import numpy as np

from ..base import Observation, Transition
from .arena import DECISION_SECONDS, DECISION_TICKS, HP, OBS_VERSION, V5_ENTITY, V5_OBS_VERSION, V5_TIMERS, Arena, pending_cells
from .bots import available_bots, bot_class
from .catalog import CLASSIC_DECKS
from .targets import LeagueTargets, V5Targets

# LadderMatch starts draining on the tick after this elapsed tiebreak time.
TIEBREAK_DRAIN_MS = 3250


def deal_plan(catalog, deck, seeds, batch_seed):
    if deck == "classic6":
        return catalog.classic_plan(seeds, batch_seed)
    if deck == "random":
        return {}
    cards = CLASSIC_DECKS[deck]
    return {int(seed): (cards, cards) for seed in seeds}


@dataclass(frozen=True)
class OpeningPlan:
    seeds: tuple[int, ...]
    decks: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]

    def as_dict(self):
        return dict(zip(self.seeds, self.decks, strict=True))


def opening_plan(adapter, games, seed):
    environment = adapter.config.environment
    seeds = tuple(map(int, np.random.default_rng(seed).choice(2 ** 31, size=games, replace=False)))
    decks = deal_plan(adapter.catalog, environment.deck, seeds, seed)
    pairs = []
    for native_seed in seeds:
        left, right = decks[native_seed] if native_seed in decks else adapter.catalog.decks(native_seed)
        pairs.append((tuple(left), tuple(right)))
    return OpeningPlan(seeds, tuple(pairs))


def potential(arena):
    hp = arena.tower_hp()[:, :3].reshape(-1, 2, 3)
    princess = hp[..., 1:]
    delta = princess[:, 0].sum(1) - princess[:, 1].sum(1)
    crowns = arena.get("crowns") - arena.get("crowns_enemy")
    return 0.4 * np.column_stack((delta, -delta)).reshape(-1) + 0.25 * crowns, hp[..., 0], (princess <= 0).any(2)


def critic_observation(arena):
    other = arena.rows ^ 1
    hand_queue = np.column_stack((arena.get("hand_card"), arena.get("queue"))) + 1
    resources = np.column_stack((arena.get("elixir"), arena.get("elixir_reserved"))) / 100000
    # True entity counts and HP by owner and lane, oriented like each actor's board.
    entities = arena.training_entities
    game, entity = np.nonzero(entities["entity.present"])
    owner = entities["entity.side.true"][game, entity]
    valid = (owner >= 0) & (owner < 2)
    game, entity, owner = game[valid], entity[valid], owner[valid]
    lane = entities["entity.x.true"][game, entity] >= 9000
    hp = entities["entity.hp.true"][game, entity] / 10000
    field = np.zeros((arena.b, 2, 2, 2), np.float32)
    for side in (0, 1):
        seat = 2 * game + side
        index = seat, (owner != side).astype(int), (lane ^ (side == 0) ^ arena.flips[seat]).astype(int)
        np.add.at(field[..., 0], index, 1 / 16)
        np.add.at(field[..., 1], index, hp)
    return dict(deal=np.column_stack((hand_queue, hand_queue[other])).astype(np.int16),
                resources=np.column_stack((resources, resources[other])).astype(np.float32),
                field=field.reshape(arena.b, -1))


class PrivilegedObservation:
    def __init__(self, arena):
        self.arena = arena
        simple = {k for k in V5_ENTITY + V5_TIMERS
                  if k not in ("dx", "dy") and (k == "buff_count" or not k.startswith("buff_"))}
        # Velocity is absent from the true registry. The public token summary retains it.
        names = {"entity.present", "entity.target.true", "entity.buff.true", "entity.buff_ms.true"}
        names.update("entity." + k + ".true" for k in simple)
        names.update("enemy." + k + ".true" for k in (
            "hand.card", "hand.cost", "hand.pending", "hand.refill_ms", "queue", "elixir",
            "elixir_reserved", "pending.card", "pending.x", "pending.y", "pending.ticks",
        ))
        self.fields = arena.registry.view(arena.v.fields, names)
        self.entity_columns = tuple(self.entity_column(key) for key in V5_ENTITY + V5_TIMERS)

    def entity_column(self, key):
        if key in ("dx", "dy"):
            return None
        if key.startswith("buff_") and key != "buff_count":
            name, index = key.rsplit("_", 1)
            return self.fields[f"entity.{name}.true"][..., int(index)]
        return self.fields[f"entity.{key}.true"]

    def entities(self):
        a, fields = self.arena, self.fields
        if a.native_packing:
            return a.native_v5(self.entity_columns, fields["entity.present"], fields["entity.target.true"],
                               privileged=True)
        present = fields["entity.present"].astype(bool)
        counts = present.sum(1)
        width = max(1, int(counts.max()))
        batch = a.rows[:, None] // 2
        if np.array_equal(present, np.arange(present.shape[1]) < counts[:, None]):
            rows = np.arange(width)[None, :]
        else:
            rows = np.argsort(~present, axis=1, kind="stable")[batch[:, 0], :width]
        seat = a.rows[:, None] % 2
        raw = np.empty((a.b, width, len(V5_ENTITY) + len(V5_TIMERS)), np.int32)
        target = fields["entity.target.true"][batch, rows] >= 0
        for i, key in enumerate(V5_ENTITY + V5_TIMERS):
            if key in ("dx", "dy"):
                raw[..., i] = 0
                continue
            if key.startswith("buff_ms_"):
                value = fields["entity.buff_ms.true"][batch, rows, int(key[-1])]
            elif key.startswith("buff_") and key != "buff_count":
                value = fields["entity.buff.true"][batch, rows, int(key[-1])]
            else:
                value = fields["entity." + key + ".true"][batch, rows]
            if key == "side":
                value = np.where(value < 2, value ^ seat, value)
            if key in ("x", "target_x", "aim_x"):
                known = target if key == "target_x" else value >= 0
                value = np.where((seat == 0) & known, 18000 - value, value)
            if key in ("y", "target_y", "aim_y"):
                known = target if key == "target_y" else value >= 0
                value = np.where((seat == 1) & known, 32000 - value, value)
            raw[..., i] = value
        return a.pack_v5(raw, counts[batch[:, 0]], target)

    def snapshot(self):
        a, fields = self.arena, self.fields
        def enemy(key):
            view = fields["enemy." + key + ".true"]
            return view.reshape(a.b, *view.shape[2:])

        own_hand, own_queue = a.get("hand_card"), a.get("queue")
        enemy_hand, enemy_queue = enemy("hand.card"), enemy("queue")
        own_cards = np.column_stack((own_hand, own_queue))
        enemy_cards = np.column_stack((enemy_hand, enemy_queue))
        own_visible = (own_cards[..., None] == a.get("enemy_seen")[a.rows ^ 1, None]).any(-1) & (own_cards >= 0)
        enemy_visible = (enemy_cards[..., None] == a.get("enemy_seen")[:, None]).any(-1) & (enemy_cards >= 0)
        def card_state(cost, pending, visible):
            b = len(cost)
            return np.stack((np.broadcast_to(np.arange(8) / 7, (b, 8)), np.pad(cost / 10, ((0, 0), (0, 4))),
                             np.pad(pending, ((0, 0), (0, 4))), visible), -1)

        own_pending = a.get("pending_card")
        enemy_pending = enemy("pending.card")
        pending_cards = np.column_stack((own_pending, enemy_pending)) + 1
        pending = np.stack([np.column_stack((a.get("pending_" + k), top - enemy("pending." + k)
                                              if top else enemy("pending." + k)))
                            for k, top in (("x", 18000), ("y", 32000), ("ticks", 0))], -1)
        pending[a.flips, :, 0] = 18000 - pending[a.flips, :, 0]
        pending[pending_cards == 0] = 0
        resources = np.column_stack((a.get("elixir"), a.get("elixir_reserved"),
                                     enemy("elixir"), enemy("elixir_reserved"),
                                     a.get("hand_refill_ms") * 50, enemy("hand.refill_ms") * 50)) / 100000
        return dict(
            **self.entities(), cards=np.column_stack((own_cards, enemy_cards)).astype(np.int16) + 1,
            card_state=np.concatenate((card_state(a.get("hand_cost"), a.get("hand_pending"), own_visible),
                                       card_state(enemy("hand.cost"), enemy("hand.pending"), enemy_visible)),
                                      1).astype(np.float16),
            pending_card=pending_cards.astype(np.int16),
            pending_cell=pending_cells(pending[..., :2], pending_cards),
            pending_state=(pending / np.array([18000, 32000, 20])).astype(np.float16),
            resources=resources.astype(np.float16),
        )


def terminal_margin(hp, crowns, scale):
    """One signed score per game from both physical seats' three raw tower HPs."""
    low = np.where(hp > 0, hp, np.iinfo(np.int32).max)
    low[..., 0] = hp[..., 0]
    minimum = low.min(-1)
    margin = (2 * (crowns[:, 0] - crowns[:, 1]) + (minimum[:, 0] - minimum[:, 1]) / scale) / 7
    if np.any(np.abs(margin) > 1 + 1e-6):
        raise ValueError("CR terminal margin outside [-1, 1]")
    return margin.astype(np.float32)


def cap_wait_step(duration, selectable_cap, wait, grace):
    elapsed = duration + DECISION_SECONDS
    exposure = np.where(selectable_cap, np.clip(elapsed - grace, 0, DECISION_SECONDS), 0)
    return np.where(selectable_cap & wait, elapsed, 0), exposure


class ArenaSession:
    def __init__(self, adapter, games, seed, training, *, shaping=None, opening=None):
        self.adapter = adapter
        self.arena = Arena(games, adapter.config.environment.threads, fast_headers=True,
                           catalog=adapter.catalog)
        self.training = training
        self.v5 = adapter.config.network.arch == "battlenet_v5"
        self.privileged = PrivilegedObservation(self.arena) if self.training and self.v5 else None
        self.done = np.zeros(games, dtype=bool)
        if training:
            self.arena.flip_seed = adapter.config.run.seed
        try:
            self.reset_episode(seed, shaping=adapter.config.train.shape_weight > 0 if shaping is None else shaping,
                               opening=opening)
        except BaseException:
            self.close()
            raise

    def reset_episode(self, seed, *, shaping, opening=None):
        arena, config = self.arena, self.adapter.config
        opening = opening or opening_plan(self.adapter, arena.games, seed)
        self.seeds = opening.seeds
        arena.plan = opening.as_dict()
        arena.reset(self.seeds)
        self.done.fill(False)
        collector = V5Targets if self.v5 else LeagueTargets
        self.target_collector = collector(arena) if self.training and config.train.auxiliary_weight else None
        self.shaping = self.training and (shaping or self.v5)
        self.previous = potential(arena) if self.shaping else None
        if self.training and self.v5:
            maxima = np.column_stack([arena.get(k.replace("_hp", "_max_hp")) for k in HP[:3]])
            self.margin_scale = maxima.reshape(arena.games, 2, 3).max((1, 2))
            self.predrain = np.full(arena.games, np.nan, dtype=np.float32)
            self.margin = np.empty(arena.games, dtype=np.float32)
        self.cap_grace = config.train.cap_wait_grace_seconds
        self.cap_duration = (np.zeros(arena.b, dtype=np.float32)
                             if self.training and config.train.cap_wait_cost_per_second else None)

    def opening_fingerprint(self, start=0, stop=None):
        arena = self.arena
        rows = slice(2 * start, None if stop is None else 2 * stop)
        fields = ("deck", "hand_card", "queue", "next_card", "hand_cost", "hand_pending")
        return tuple(arena.get(k)[rows].tobytes() for k in fields) + (arena.v.masks[start:stop].tobytes(),)

    def check_paired_opening(self):
        pairs = len(self.seeds) // 2
        flips = self.arena.flips
        if (self.seeds[:pairs] != self.seeds[pairs:]
                or not np.array_equal(flips[:2 * pairs], flips[2 * pairs:])
                or self.opening_fingerprint(0, pairs) != self.opening_fingerprint(pairs)):
            raise RuntimeError("Paired CR openings differ after switching policy seats")

    def record_targets(self, frame: Observation):
        """Complete the training view of the current observation before stepping."""
        if self.privileged is not None:
            frame.privileged = self.privileged.snapshot()
        if self.training and self.adapter.config.selfplay.cf_regret_weight:
            frame.private = critic_observation(self.arena)
        if self.target_collector is not None:
            if self.v5:
                self.target_collector.record(self.arena, self.entity_rows)
            else:
                self.target_collector.record(self.arena)

    def observe(self, *, training=False, defer_targets=False):
        version = V5_OBS_VERSION if self.v5 else OBS_VERSION
        tag_entities = self.v5 and training and self.target_collector is not None
        include_events = self.adapter.config.network.memory_mode != "frame_lstm"
        value = self.arena.observe(version, self.adapter.config.enemy_elixir_input(), include_events,
                                   entity_rows=tag_entities)
        if tag_entities:
            public, self.entity_rows = value
        else:
            public = value
        frame = Observation(public, {}, at_cap=self.arena.at_cap() if training else None)
        if training and not defer_targets:
            self.record_targets(frame)
        return frame

    def observe_views(self, contracts):
        history = self.arena.history(self.arena.get("tick"))
        return {key: self.arena.observe(*key, history=history) for key in dict.fromkeys(contracts)}

    def step(self, actions):
        arena = self.arena
        cmd, pos = actions.T
        native = np.where(cmd == 0, 0, 1 + (cmd - 1) * 576 + pos)
        live = ~self.done.repeat(2)
        cap_exposure = None
        if self.cap_duration is not None:
            # Use the integer bars before stepping, including reservations.
            cap = arena.at_cap()
            playable = arena.v.masks[:, :, 1:2305].reshape(arena.b, 4, 576).any(axis=-1)
            selectable = (playable & (arena.get("hand_card") >= 0)).any(axis=-1)
            self.cap_duration, cap_exposure = cap_wait_step(
                self.cap_duration, live & cap & selectable, cmd == 0, self.cap_grace)
        arena.advance(np.where(live, native, 0))
        if np.any(arena.failed):
            raise RuntimeError(f"CR simulator rejected trajectory: {arena.incidents}")
        done = arena.v.dones.astype(bool) & ~self.done
        self.done |= done
        if self.training and self.v5:
            self.record_terminal(done, live[::2])
        if self.cap_duration is not None:
            self.cap_duration[done.repeat(2)] = 0
        scores = arena.v.rewards
        if np.any(scores[done, 0] != -scores[done, 1]):
            raise RuntimeError("CR expected complementary rewards")
        reward = np.zeros(len(native), dtype=np.float32)
        if self.shaping:
            before, before_king, open_lane = self.previous
            self.previous = potential(arena)
            after, after_king, _ = self.previous
            king = (after_king - before_king) * open_lane
            delta = 0.2 * (king[:, 0] - king[:, 1])
            reward = ((after - before + np.column_stack((delta, -delta)).reshape(-1)) * live).astype(np.float32)
        return Transition(done, (scores[:, 0] + 1) * 0.5, reward, cap_wait_exposure=cap_exposure)

    def record_terminal(self, done, live):
        arena = self.arena
        candidates = np.flatnonzero(live & np.isnan(self.predrain) & (arena.get("section_left_ms")[::2] <= 0))
        step_ms = DECISION_TICKS * arena.s.scales["ms_per_tick"]
        before_drain = []
        for g in candidates:
            elapsed = arena.matches[g].getTiebreakMs()
            if elapsed > TIEBREAK_DRAIN_MS:
                raise RuntimeError("Missed the CR pre-drain tiebreak frame")
            if elapsed > 0 and elapsed + step_ms > TIEBREAK_DRAIN_MS:
                before_drain.append(g)
        if not before_drain and not done.any():
            return
        hp = np.column_stack([arena.get(k) for k in HP[:3]]).reshape(arena.games, 2, 3)
        crowns = arena.get("crowns").reshape(arena.games, 2)
        margin = terminal_margin(hp, crowns, self.margin_scale)
        self.predrain[before_drain] = margin[before_drain]
        self.margin[done] = np.where(np.isnan(self.predrain[done]), margin[done], self.predrain[done])
        if done.any() and self.target_collector is not None:
            self.target_collector.record_terminal(arena, done)

    def bot(self, name, obs, seats):
        if not hasattr(self, "_bots"):
            self._bots = {}
        if name not in self._bots:
            if name not in available_bots(self.arena.catalog.names):
                raise ValueError(f"{name} is unavailable for this deck")
            self._bots[name] = bot_class(name)().bind(self.arena.v)
        bot = self._bots[name]
        actions = []
        for s in seats:
            game, seat = divmod(int(s), 2)
            seed = int(self.seeds[game])
            tick = int(self.arena.get("tick")[s])
            native = int(bot(self.arena.raw[s], self.arena.v.masks[game, seat], np.random.default_rng([seed, seat, tick])))
            actions.append((0, 0) if native == 0 else (1 + (native - 1) // 576, (native - 1) % 576))
        return np.array(actions, dtype=np.int64)

    def close(self):
        self.arena.close()


