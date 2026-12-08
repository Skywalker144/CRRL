"""Vectorized CR sessions. crforge owns the native worker threads."""

from dataclasses import dataclass

import numpy as np

from ..base import Observation, Transition
from .arena import DECISION_SECONDS, Arena
from .catalog import CLASSIC_DECKS
from .targets import LeagueTargets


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
        self.target_collector = LeagueTargets(arena) if self.training and config.train.auxiliary_weight else None
        self.shaping = self.training and shaping
        self.previous = potential(arena) if self.shaping else None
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

    def record_targets(self):
        if self.target_collector is not None:
            self.target_collector.record(self.arena)

    def observe(self, *, training=False, defer_targets=False):
        public = self.arena.observe()
        if training and not defer_targets:
            self.record_targets()
        private = (critic_observation(self.arena)
                   if training and self.training and self.adapter.config.selfplay.cf_regret_weight else {})
        return Observation(public, private)

    def step(self, actions):
        arena = self.arena
        cmd, pos = actions.T
        native = np.where(cmd == 0, 0, 1 + (cmd - 1) * 576 + pos)
        live = ~self.done.repeat(2)
        cap_exposure = None
        if self.cap_duration is not None:
            # Use the integer bars before stepping, including reservations.
            cap = arena.get("elixir") - arena.get("elixir_reserved") >= 99900
            playable = arena.v.masks[:, :, 1:2305].reshape(arena.b, 4, 576).any(axis=-1)
            selectable = (playable & (arena.get("hand_card") >= 0)).any(axis=-1)
            self.cap_duration, cap_exposure = cap_wait_step(
                self.cap_duration, live & cap & selectable, cmd == 0, self.cap_grace)
        arena.advance(np.where(live, native, 0))
        if np.any(arena.failed):
            raise RuntimeError(f"CR simulator rejected trajectory: {arena.incidents}")
        done = arena.v.dones.astype(bool) & ~self.done
        self.done |= done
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

    def bot(self, name, obs, seats):
        if not hasattr(self, "_bots"):
            self._bots = {}
        if name not in self._bots:
            if name == "ScriptedBot":
                from crforge_env.scripted import ScriptedBot
                bot = ScriptedBot()
            elif name == "PekkaBot" and self.adapter.deck == CLASSIC_DECKS["pekka-bridge"]:
                from .pekka_bot import PekkaBot
                bot = PekkaBot()
            else:
                raise ValueError(f"{name} is unavailable for this deck")
            self._bots[name] = bot.bind(self.arena.v)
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


