"""Shared on-policy collection, stateless epochs and recurrent BPTT."""

from collections import OrderedDict, defaultdict
from contextlib import closing, nullcontext
from dataclasses import dataclass, field, replace
from inspect import Parameter, signature
import math
from pathlib import Path
import time
from typing import Iterator

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..config import Config
from ..games import get_adapter
from ..games.base import GameAdapter, RolloutBatch, RolloutFrames, to_device
from ..provenance import cpu_state, load
from . import magnets, regularizers, returns, surrogates
from .action_space import chain_kl
from .frozen_cache import FrozenPolicyCache
from .league import MainMixture, Opponent
from .schedules import KLAdaptiveLR, scale
from .sm_search import search_cross_entropy

CHECKPOINT_VERSION = 2


@dataclass
class _Stream:
    session: object
    hidden: torch.Tensor | None
    critic_state: torch.Tensor | None
    reference_state: torch.Tensor | None
    seat_opponents: list[Path | None]
    age: np.ndarray | None = None
    prefix_public: dict[str, np.ndarray] = field(default_factory=dict)
    prefix_private: dict[str, np.ndarray] = field(default_factory=dict)

    def remember(self, obs, adapter, privileged):
        seats = np.arange(len(self.age))

        def append(prefix, fields, keys):
            for key in keys:
                value = fields[key]
                if key not in prefix:
                    prefix[key] = np.empty((len(seats), adapter.max_steps, *value.shape[1:]),
                                           dtype=value.dtype)
                prefix[key][seats, self.age] = value

        append(self.prefix_public, obs.public, getattr(adapter, "prefix_public_fields", obs.public))
        if privileged:
            append(self.prefix_private, obs.private, getattr(adapter, "prefix_private_fields", obs.private))
        self.age += 1


class _RolloutTransfers:
    """Stage actor outputs by contiguous row ranges, then wait once before stepping."""

    def __init__(self, device, rows, heads, *, behavior, shaping):
        fields = dict(actions=((rows, heads), torch.int64), logp=((rows, heads), torch.float32),
                      value=((rows,), torch.float32))
        if behavior:
            fields["behavior"] = fields["logp"]
        if shaping:
            fields["shape"] = fields["value"]
        self.device = device
        self.host = {key: torch.empty(size, dtype=dtype, pin_memory=device.type == "cuda")
                     for key, (size, dtype) in fields.items()}
        self.arrays = {key: value.numpy() for key, value in self.host.items()}

    def send(self, key, positions, value):
        self.host[key][positions].copy_(value, non_blocking=True)

    def wait(self):
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()


def device_generator(adapter, seed):
    device = adapter.device if adapter.recurrent else "cpu"
    return torch.Generator(device=device).manual_seed(seed)


def native_seed(rng):
    return int(rng.integers(0, 2 ** 31))


def take_fields(fields, index):
    return {name: value[index] for name, value in fields.items()}


def _accepts_keyword(hook, name):
    parameters = signature(hook).parameters
    keyword = parameters.get(name)
    return ((keyword is not None and keyword.kind in {Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY})
            or any(p.kind == Parameter.VAR_KEYWORD for p in parameters.values()))


def initialized(adapter, seed, factory):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = factory()
    return model.to(adapter.device) if model is not None else None


def verify_policy(payload: dict, adapter, *, initialization=False) -> None:
    if (payload.get("version") != CHECKPOINT_VERSION or payload.get("kind") != "splab-policy"
            or payload.get("signature") != adapter.config.signature()):
        raise ValueError("Checkpoint game, policy architecture or prior differs from the configured policy")
    if payload["identity"] != adapter.identity():
        if not initialization or adapter.config.game != "lol":
            raise ValueError("Checkpoint simulator identity differs from the configured environment")
        # Arena duration can differ for weight initialization with the same champion roster.
        def rules(spec):
            specs = spec if isinstance(spec, list) else [spec]
            return [{**item, "arena": {k: v for k, v in item["arena"].items() if k != "limit"}} for item in specs]
        if rules(payload["identity"]["spec"]) != rules(adapter.identity()["spec"]):
            raise ValueError("LoL checkpoint champion or arena rules differ")


class Trainer:
    def __init__(self, config: Config, folder: Path, adapter: GameAdapter | None = None):
        self.config, self.folder = config, folder
        self.device = torch.device(config.run.device)
        self.adapter = adapter if adapter is not None else get_adapter(config.game)(config, self.device)
        seed = config.run.seed
        self.net = initialized(self.adapter, seed, self.adapter.model)
        self.critic = initialized(self.adapter, seed + 1, self.adapter.critic)
        self.privileged_value = self.critic is not None and config.network.privileged_critic
        self.ema = self.frozen()
        self._opponents = OrderedDict()
        self._fixed_slots = (not self.adapter.recurrent and config.train.cuda_graph and self.device.type == "cuda")
        self._rollout_learner: nn.Module | None = None
        self._opponent_slots: list[nn.Module] = []
        self._slot_paths: list[Path | None] = []
        self._slot_last_used: list[int] = []
        self._slot_tick = 0
        self._streams: dict[str, _Stream] = {}
        self._episode_session = None
        self.reset("learner", seed, None, reuse_initial=True)

    def close(self):
        if self._episode_session is not None:
            self._episode_session.close()
            self._episode_session = None
        for stream in self._streams.values():
            stream.session.close()
        self._streams.clear()
        if not self.adapter.recurrent and hasattr(self.adapter, "clear_actors"):
            self.adapter.clear_actors(set())
        self._opponents.clear()
        self._opponent_slots.clear()
        self._slot_paths.clear()
        self._slot_last_used.clear()
        self._rollout_learner = None

    def frozen(self):
        return magnets.frozen_copy(self.net)

    def reset(self, scope, seed, weights, *, reuse_initial=False, keep_stream=False):
        if not keep_stream:
            stream = self._streams.pop(scope, None)
            if stream is not None:
                stream.session.close()
        if weights is None and not reuse_initial:
            model = initialized(self.adapter, seed, self.adapter.model)
            self.net.load_state_dict(model.state_dict())
        self.ema.load_state_dict(self.net.state_dict())
        if weights is not None:
            payload = load(weights) if isinstance(weights, Path) else weights
            verify_policy(payload, self.adapter, initialization=True)
            self.ema.load_state_dict(payload["model"])
            self.net.load_state_dict(payload["model"])
        if self.critic is not None and not reuse_initial:
            self.critic.load_state_dict(initialized(self.adapter, seed + 1, self.adapter.critic).state_dict())
        train = self.config.train
        optimizer_kwargs = dict(lr=train.lr, eps=1e-5, weight_decay=train.weight_decay,
                                fused=self.device.type == "cuda")
        self.optimizer = torch.optim.AdamW(self.net.parameters(), **optimizer_kwargs)
        self.critic_optimizer = (torch.optim.AdamW(self.critic.parameters(), **optimizer_kwargs)
                                 if self.critic is not None else None)
        self.optimizers = (self.optimizer, self.critic_optimizer) if self.critic_optimizer else (self.optimizer,)
        self.scope, self.seed, self.update = scope, seed, 0
        self.grad_steps = 0
        if not keep_stream and hasattr(self.adapter, "prepare_update"):
            self.adapter.prepare_update(self.net, self.update)
            self.adapter.prepare_update(self.ema, self.update)
        self.rng = np.random.default_rng(seed)
        self.generator = device_generator(self.adapter, seed + 1)
        self.lr = KLAdaptiveLR(train.kl_target, low=train.kl_target_low, high=train.kl_target_high,
                               up=train.kl_lr_up, down=train.kl_lr_down,
                               min_scale=train.lr_scale_min, max_scale=train.lr_scale_max)
        self.anchor_kl = 0.0
        self.magnet = magnets.Magnet(self.config.selfplay, self.folder / "magnets" / scope, self.frozen,
                                     defer_cleanup=self.config.selfplay.league_mode == "mixed_league")
        if not self.adapter.recurrent and not self._fixed_slots:
            self.adapter.clear_actors({self.net})
        if keep_stream and not reuse_initial:
            self._refresh_stream()

    @torch.no_grad()
    def _refresh_stream(self, *, actor_seats=None):
        stream = self._streams.get(self.scope)
        if stream is None or stream.age is None:
            return

        def refresh(model, state, prefix, seats):
            seats = seats[np.argsort(stream.age[seats], kind="stable")]
            train = self.config.train
            batch = max(1, train.minibatch // train.bptt)
            for offset in range(0, len(seats), batch):
                group = seats[offset:offset + batch]
                order = self.adapter.prefix_order(stream.age[group])
                rows = group[order.seats.numpy()]
                times = order.times.numpy()
                obs = {key: to_device(values[rows, times], self.device)
                       for key, values in prefix.items()}
                state[:, :, group] = self.adapter.rehydrate(model, order, obs)

        alive = stream.age > 0
        if actor_seats is not None:
            refresh(self.net, stream.hidden, stream.prefix_public, actor_seats[alive[actor_seats]])
            return
        learner = np.fromiter((path is None for path in stream.seat_opponents), dtype=bool, count=len(alive))
        refresh(self.net, stream.hidden, stream.prefix_public, np.flatnonzero(alive & learner))
        if self.privileged_value:
            refresh(self.critic, stream.critic_state, stream.prefix_private, np.flatnonzero(alive))

    def policy(self, *, update=None):
        return dict(version=CHECKPOINT_VERSION, kind="splab-policy",
                    update=self.update if update is None else update, signature=self.config.signature(),
                    identity=self.adapter.identity(), config=self.config.serializable(),
                    model=cpu_state(self.ema.state_dict()))

    def _advance_averages(self, interval: str, completed: int) -> None:
        self.magnet.advance(self.net, interval)
        train = self.config.train
        if train.policy_ema_interval == interval:
            tau = 1 - train.policy_ema
            if train.ema_warmup:
                tau = max(tau, 1 / completed)
            magnets.blend_parameters(self.ema, self.net, tau)

    def play(self, left, right, pairs, seed):
        from ..evaluation import match
        # Mixed league journals each one-off admission verdict with its opponent identities.
        cache = None if self.config.selfplay.league_mode == "mixed_league" else self.folder / "match-cache"
        return match(self.adapter, left, right, pairs=pairs, seed=seed, cache=cache)

    def _load_opponent(self, path: Path, limit: int):
        model = self._opponents.get(path)
        if model is None:
            payload = load(path)
            verify_policy(payload, self.adapter)
            if len(self._opponents) >= limit:
                self._opponents.popitem(last=False)
            model = self.frozen()
            model.load_state_dict(payload["model"])
            self._opponents[path] = model
        self._opponents.move_to_end(path)
        return model

    def roster(self, opponents):
        limit = self.config.selfplay.active_opponents
        if len(opponents) > limit:
            # IID residency draws retain the original per-game marginal over
            # the full opponent distribution even with a finite GPU roster.
            chosen = self.rng.choice(len(opponents), size=limit, p=[opp.weight for opp in opponents])
            ids, counts = np.unique(chosen, return_counts=True)
            opponents = tuple(Opponent(opponents[i].file, float(n / limit)) for i, n in zip(ids, counts))
        if self._fixed_slots:
            return opponents, self._slot_roster([item.file for item in opponents], limit)
        models = [self.net]
        if self.scope in self._streams:
            limit = max(2 * limit, len(opponents) + 3)
        for item in opponents:
            models.append(self._load_opponent(item.file, limit))
        if not self.adapter.recurrent:
            self.adapter.clear_actors(set(models))
        return opponents, tuple(models)

    def _slot_roster(self, paths, limit):
        if self._rollout_learner is None:
            self._rollout_learner = self.frozen()
        self._rollout_learner.load_state_dict(self.net.state_dict())
        models = [self._rollout_learner]
        requested = set(paths)
        # Reserve hits before any miss can overwrite a slot used by this rollout.
        slots = {path: idx for idx, path in enumerate(self._slot_paths) if path in requested}
        for path in paths:
            idx = slots.get(path)
            if idx is None:
                payload = load(path)
                verify_policy(payload, self.adapter)
                if len(self._opponent_slots) < limit:
                    idx = len(self._opponent_slots)
                    slot = self.frozen()
                    slot.load_state_dict(payload["model"])
                    self._opponent_slots.append(slot)
                    self._slot_paths.append(path)
                    self._slot_last_used.append(0)
                else:
                    idx = min((i for i, resident in enumerate(self._slot_paths) if resident not in requested),
                              key=self._slot_last_used.__getitem__)
                    self._slot_paths[idx] = None
                    self._opponent_slots[idx].load_state_dict(payload["model"])
                    self._slot_paths[idx] = path
                slots[path] = idx
            self._slot_tick += 1
            self._slot_last_used[idx] = self._slot_tick
            models.append(self._opponent_slots[idx])
        return tuple(models)

    def assign(self, games, assignment, opponents, historical_ratio=1.0):
        if len(games):
            assignment[2 * games] = assignment[2 * games + 1] = 0
        if isinstance(opponents, MainMixture):
            labels, counts = opponents.draw(len(games), self.rng)
            seats = 2 * games + self.rng.integers(0, 2, len(games))
            assignment[seats] = labels
            return counts
        if opponents and len(games) and historical_ratio > 0:
            selected = games if historical_ratio >= 1.0 else games[self.rng.random(len(games)) < historical_ratio]
            if len(selected):
                seats = 2 * selected + self.rng.integers(0, 2, len(selected))
                assignment[seats] = 1 + self.rng.choice(len(opponents), len(selected),
                                                        p=[opp.weight for opp in opponents])

    def search_actions(self, session, models, assignment, hidden, acting, orders, value, time_index, targets):
        cfg = self.config.selfplay
        for game in np.flatnonzero(acting[::2]):
            full = self.rng.random() >= cfg.cheap_search_prob
            sims = cfg.search_full_sims if full else cfg.search_cheap_sims
            if sims == 0:
                continue
            seats = slice(2 * game, 2 * game + 2)
            players = tuple(models[i] for i in assignment[seats])
            result, root_values, state = self.adapter.search(session.native.duel(game), players,
                                                            hidden[:, :, seats], sims, self.rng)
            for side, (actions, policy) in enumerate(zip(result.candidates, result.policy)):
                row = 2 * game + side
                if assignment[row] == 0:
                    orders[row] = actions[self.rng.choice(len(policy), p=policy)]
                    value[row] = root_values[side]
                    hidden[:, :, row] = state[:, :, side]
                    acting[row] = False
                    if full:
                        targets[time_index, row] = actions, policy

    def _shape_weight(self) -> float:
        train = self.config.train
        if train.shape_weight <= 0:
            return 0.0
        if train.shape_decay_updates > 0:
            return train.shape_weight * scale("piecewise_hold_cosine", self.update, train.shape_decay_updates,
                                              hold=train.shape_hold_updates)
        return train.shape_weight

    @torch.no_grad()
    def collect(self, opponents=(), *, record=None, reference=None, alpha=0.0, historical_ratio=1.0):
        adapter, train = self.adapter, self.config.train
        games = self.config.environment.games
        rows = 2 * games
        mixture = opponents if isinstance(opponents, MainMixture) else None
        opponents, models = self.roster(mixture.pfsp + mixture.exploiters if mixture else opponents)
        live = np.ones(rows, dtype=bool)
        vtrace = train.use_vtrace or train.behavior_temperature != 1
        behavior_terms = []
        search_targets = {} if self.config.selfplay.search_mode == "sm_mcts" else None
        complete_games = adapter.fixed_episode_batch or search_targets is not None
        persistent = not complete_games
        new_episode_session = getattr(adapter, "training_session", None) if adapter.fixed_episode_batch else None
        shape_w = self._shape_weight()
        stream = self._streams.get(self.scope) if persistent else None
        if stream is not None:
            session = stream.session
            hidden = stream.hidden
            critic_state = stream.critic_state
            if reference is None:
                reference_state = None
            elif stream.reference_state is None:
                reference_state = adapter.initial(reference, rows, self.device)
            else:
                reference_state = stream.reference_state
            seat_opponents = stream.seat_opponents
            path_to_label = {opp.file: i + 1 for i, opp in enumerate(opponents)}
            model_list = list(models)
            new_learner_seats = []
            limit = max(2 * self.config.selfplay.active_opponents, len(model_list) + 2)
            assignment = np.zeros(rows, dtype=np.int64)
            for seat_idx, path in enumerate(seat_opponents):
                if path is None:
                    continue
                label = path_to_label.get(path)
                if label is None:
                    if path.is_file():
                        model_list.append(self._load_opponent(path, limit))
                        label = len(model_list) - 1
                        path_to_label[path] = label
                    else:
                        seat_opponents[seat_idx] = None
                        label = 0
                        new_learner_seats.append(seat_idx)
                assignment[seat_idx] = label
            if new_learner_seats:
                self._refresh_stream(actor_seats=np.asarray(new_learner_seats))
            models = tuple(model_list)
            mixture_counts = None
            if mixture is not None:
                exp_files = {opp.file for opp in mixture.exploiters}
                mixture_counts = np.zeros(3, dtype=np.int64)
                for g in range(games):
                    opp_path = seat_opponents[2 * g] or seat_opponents[2 * g + 1]
                    if opp_path is None:
                        mixture_counts[0] += 1
                    elif opp_path in exp_files:
                        mixture_counts[2] += 1
                    else:
                        mixture_counts[1] += 1
        else:
            assignment = np.zeros(rows, dtype=np.int64)
            mixture_counts = self.assign(np.arange(games), assignment, mixture or opponents, historical_ratio)
            hidden = adapter.initial(self.net, rows, self.device)
            critic_state = adapter.initial(self.critic, rows, self.device) if self.privileged_value else None
            reference_state = adapter.initial(reference, rows, self.device) if reference is not None else None
            seat_opponents = [None if label == 0 else opponents[label - 1].file for label in assignment]
            seed = native_seed(self.rng)
            if new_episode_session is None:
                session = adapter.session(games, seed, training=True)
            elif self._episode_session is None:
                session = self._episode_session = new_episode_session(games, seed, shaping=shape_w > 0)
            else:
                session = self._episode_session
                session.reset_episode(seed, shaping=shape_w > 0)
            if persistent:
                age = np.zeros(rows, dtype=np.intp) if adapter.recurrent else None
                stream = _Stream(session, hidden, critic_state, reference_state, seat_opponents, age=age)
                self._streams[self.scope] = stream
        init_hidden = hidden.clone() if hidden is not None else None
        init_critic = critic_state.clone() if critic_state is not None else None
        frames, actions, terms, probs, scores, ends, active = [], [], [], [], [], [], []
        shape_values, shape_rewards, rnad_rewards, hp_after = [], [], [], []
        completed, metrics = [], defaultdict(float)
        transfers = _RolloutTransfers(self.device, rows, len(adapter.head_names),
                                      behavior=vtrace, shaping=shape_w > 0)
        record_targets = getattr(session, "record_targets", None)
        # Keep recurrent autocast weight casts alive across decisions. The adapter's
        # nested scopes still select the exact operations which run under BF16.
        cast_scope = (torch.autocast("cuda", enabled=False)
                      if adapter.recurrent and self.device.type == "cuda" and train.bf16 else nullcontext())
        with cast_scope, (nullcontext(session) if persistent or new_episode_session is not None else closing(session)):
            steps = adapter.max_steps if complete_games else train.rollout_steps
            for t in range(steps):
                frame = (session.observe(training=True) if record_targets is None
                         else session.observe(training=True, defer_targets=True))
                if stream is not None and stream.age is not None:
                    stream.remember(frame, adapter, self.privileged_value)
                frames.append(frame)
                active.append(live & (assignment == 0))
                step_actions = np.zeros((rows, len(adapter.head_names)), dtype=np.int64)
                logp = np.zeros_like(step_actions, dtype=np.float32)
                value = np.zeros(rows, dtype=np.float32)
                shape = np.zeros(rows, dtype=np.float32) if shape_w > 0 else None
                acting = live
                if search_targets is not None:
                    acting = live.copy()
                    self.search_actions(session, models, assignment, hidden, acting, step_actions, value, t,
                                        search_targets)
                behavior = np.zeros_like(logp) if vtrace else None
                staged = []
                seen_actors = set()
                offset = 0
                for label, model in enumerate(models):
                    seats = np.flatnonzero(acting & (assignment == label))
                    if not len(seats):
                        continue
                    if self._fixed_slots and model in seen_actors:
                        # A duplicate roster entry can reuse the same pinned actor input.
                        transfers.wait()
                    seen_actors.add(model)
                    if hidden is not None:
                        state_seats = to_device(seats, self.device)
                        state = hidden[:, :, state_seats]
                    else:
                        state = None
                    out = adapter.act(model, take_fields(frame.public, seats), state, self.generator,
                                      train.behavior_temperature)
                    positions = slice(offset, offset + len(seats))
                    offset += len(seats)
                    transfers.send("actions", positions, out.actions)
                    if search_targets is None:
                        transfers.send("logp", positions, out.logp)
                    if vtrace and out.behavior_logp is not None:
                        transfers.send("behavior", positions, out.behavior_logp)
                    if not self.privileged_value:
                        transfers.send("value", positions, out.value)
                    if hidden is not None:
                        hidden[:, :, state_seats] = out.state
                    has_shape = shape is not None and out.shape is not None
                    if has_shape:
                        transfers.send("shape", positions, out.shape)
                    staged.append((seats, positions, out.behavior_logp is not None, has_shape))
                if self.privileged_value:
                    private = {k: to_device(v, self.device)[None] for k, v in frame.private.items()}
                    logits, critic_state = adapter.critic_value(self.critic, private, critic_state)
                    transfers.send("value", slice(None), logits[0].sigmoid())
                if record_targets is not None:
                    record_targets()
                transfers.wait()
                result_fields = transfers.arrays
                for seats, positions, has_behavior, has_shape in staged:
                    step_actions[seats] = result_fields["actions"][positions]
                    if search_targets is None:
                        logp[seats] = result_fields["logp"][positions]
                    if vtrace:
                        behavior[seats] = result_fields["behavior"][positions] if has_behavior else logp[seats]
                    if not self.privileged_value:
                        value[seats] = result_fields["value"][positions]
                    if has_shape:
                        shape[seats] = result_fields["shape"][positions]
                if self.privileged_value:
                    value[:] = result_fields["value"]
                if vtrace:
                    behavior_terms.append(behavior)
                if reference is not None:
                    obs = {k: to_device(v, self.device) for k, v in frame.public.items()}
                    action = to_device(step_actions, self.device)
                    log_ratio = to_device(logp.sum(-1), self.device)
                    if adapter.recurrent:
                        obs = {k: v[None] for k, v in obs.items()}
                        action = action[None]
                    pred = adapter.forward(reference, obs, reference_state)
                    reference_state = pred.state
                    log_ratio = log_ratio - pred.policy.selected(action)[0].sum(-1).reshape(-1)
                    delta = log_ratio.reshape(-1, 2)
                    difference = delta[:, 0] - delta[:, 1]
                    rnad_rewards.append((-alpha * torch.stack((difference, -difference), -1)
                                         .reshape(-1)).cpu().numpy() * live)
                actions.append(step_actions)
                if search_targets is None:
                    terms.append(logp)
                probs.append(value)
                if shape_w > 0:
                    shape_values.append(shape)
                result = (session.step(step_actions, live_games=live[::2]) if search_targets is not None
                          else session.step(step_actions))
                ends.append(result.done.repeat(2))
                match_score = np.column_stack((result.score, 1 - result.score))
                reward_score = result.terminal if result.terminal is not None else match_score
                scores.append((reward_score * result.done[:, None]).reshape(-1))
                if shape_w > 0:
                    shape_rewards.append(result.reward)
                if train.auxiliary_weight and adapter.recurrent:
                    hp_after.append(session.hp)
                if result.metrics:
                    for key, item in result.metrics.items():
                        metrics[key] += float(item)
                for game in np.flatnonzero(result.done):
                    completed.append(float(match_score[game, 0]))
                    opp_path = seat_opponents[2 * game] or seat_opponents[2 * game + 1]
                    if opp_path is not None and record is not None:
                        learner_seat = int(seat_opponents[2 * game] is not None)
                        record(opp_path.name, float(match_score[game, learner_seat]))
                if complete_games:
                    live &= ~ends[-1]
                    if not live.any():
                        break
                elif result.done.any():
                    if stream.age is not None:
                        stream.age[ends[-1]] = 0
                    for state in (hidden, critic_state, reference_state):
                        if state is not None:
                            state[:, :, ends[-1]] = 0
                    done_games = np.flatnonzero(result.done)
                    if mixture is None or t + 1 < steps or persistent:
                        counts = self.assign(done_games, assignment, mixture or opponents, historical_ratio)
                        for g in done_games:
                            for seat_idx in (2 * g, 2 * g + 1):
                                lbl = int(assignment[seat_idx])
                                seat_opponents[seat_idx] = None if lbl == 0 else opponents[lbl - 1].file
                        if mixture is not None and (t + 1 < steps):
                            mixture_counts += counts
            else:
                if complete_games:
                    raise RuntimeError(f"{self.config.game} match exceeded {steps} decisions")
            if complete_games:
                probs.append(np.zeros(rows, dtype=np.float32))
            else:
                last = session.observe(training=True)
                if self.privileged_value:
                    private = {k: to_device(v, self.device)[None] for k, v in last.private.items()}
                    logits, _ = adapter.critic_value(self.critic, private, critic_state)
                else:
                    obs = {k: to_device(v, self.device)[None] for k, v in last.public.items()}
                    logits = adapter.forward(self.net, obs, hidden).value
                probs.append(logits[0].sigmoid().cpu().numpy())
            if shape_w > 0:
                shape_values.append(np.zeros(rows, dtype=np.float32))
            if persistent:
                stream.hidden = hidden
                stream.critic_state = critic_state
                stream.reference_state = reference_state
                stream.seat_opponents = seat_opponents
            active, ends = np.stack(active), np.stack(ends)
            auxiliary = {}
            if train.auxiliary_weight:
                if adapter.recurrent:
                    auxiliary = adapter.targets(ends, np.stack(hp_after))
                else:
                    auxiliary = session.target_collector.targets((~np.maximum.accumulate(ends, axis=0)) | ends)

        value = np.stack(probs)
        actions_arr = np.stack(actions)
        mask_unselectable = getattr(adapter, "mask_unselectable", False)
        choice_active = active
        selectable = None
        if mask_unselectable:
            selectable = np.stack([adapter.selectable_mask(frame.public) for frame in frames])
            selected = active & selectable
            if selected.any():
                choice_active = selected
        adv_floor = 1e-6 if mask_unselectable else 1e-5

        def action_lambdas(pair):
            return np.where(adapter.idle(actions_arr), *pair).astype(np.float32)

        win_rewards = np.stack(scores)
        old_logp = np.stack(terms) if search_targets is None else None
        behavior_logp = np.stack(behavior_terms) if vtrace else None
        if vtrace:
            # A simultaneous transition depends on both seats' actions.
            # Both target actors use unit temperature, including frozen seats.
            def joint(logp):
                pair_logp = logp.reshape(len(ends), games, 2, -1).sum(axis=(2, 3), dtype=np.float64)
                return pair_logp.repeat(2, axis=1)

            correction = dict(log_pi=joint(old_logp), log_mu=joint(behavior_logp),
                              rho_bar=train.vtrace_rho_bar, c_bar=train.vtrace_c_bar)

        def estimates(values, rewards, gamma=1.0, *, policy_lam=train.lambda_a, target_lam=train.lambda_v):
            if vtrace:
                return returns.vtrace_returns(values, rewards, ends, lam=train.lambda_v, gamma=gamma, **correction)
            targets = returns.lambda_returns(values, rewards, ends, target_lam, gamma=gamma)
            advantage = (targets - values[:-1] if target_lam is policy_lam
                         else returns.gae(values, rewards, ends, policy_lam, gamma=gamma))
            return targets, returns.normalize(advantage, choice_active, floor=adv_floor)

        if search_targets is None:
            policy_lam = train.lambda_a
            if train.event_lambdas and not vtrace:
                policy_lam = action_lambdas(train.event_lambdas)
            targets, advantage = estimates(value, win_rewards, policy_lam=policy_lam)
        else:
            targets = returns.lambda_returns(value, win_rewards, ends, lam=1)
            advantage = None
        shape_targets = None
        if shape_w > 0:
            pair = getattr(adapter, "shape_event_lambdas", ())
            shape_lambdas = {}
            if pair and not vtrace:
                shape_lam = action_lambdas(pair)
                shape_lambdas = dict(policy_lam=shape_lam, target_lam=shape_lam)
            shape_targets, shape_adv = estimates(
                np.stack(shape_values), np.stack(shape_rewards), train.shape_gamma, **shape_lambdas)
            advantage += shape_w * shape_adv
            if mask_unselectable or train.shape_decay_updates > 0:
                advantage = returns.normalize(advantage, choice_active, floor=adv_floor)
        if rnad_rewards:
            zero = np.zeros_like(value)
            rewards = np.stack(rnad_rewards)
            if vtrace:
                advantage += returns.vtrace_returns(zero, rewards, ends, lam=train.lambda_a, **correction)[1]
            else:
                advantage += returns.lambda_returns(zero, rewards, ends, train.lambda_a)
        stats = dict(episodes=len(completed), decisions=int(active.sum()))
        if completed:
            stats["draw_rate"] = float(np.mean([s == 0.5 for s in completed]))
        if mixture:
            stats.update(zip(("selfplay_games", "pfsp_games", "exploiter_games"), map(int, mixture_counts)))
        if completed and metrics:
            stats.update(adapter.summarize_metrics(metrics, len(completed)))
        if search_targets is not None:
            stats["full_search_decisions"] = len(search_targets)
        rollout = RolloutBatch(frames, actions_arr, old_logp, value, advantage, targets, ends, active,
                               stats, shape_targets, behavior_logp, search_targets,
                               init_hidden=init_hidden, init_critic=init_critic, selectable=selectable)
        if hasattr(adapter, "rollout_metrics"):
            rollout.stats.update(adapter.rollout_metrics(rollout))
        if self.config.selfplay.cf_regret_weight:
            rollout.command_targets = targets
            if vtrace:
                # Condition on the realized action at t. Apply V-trace to the
                # continuation, without shrinking Q_t by the current action's rho.
                following = np.concatenate((targets[1:], value[-1:]))
                bootstrap = (1 - train.lambda_v) * value[1:] + train.lambda_v * following
                rollout.command_targets = (win_rewards + (~ends) * bootstrap).astype(np.float32)
        return rollout, auxiliary

    def batches(self, rollout: RolloutBatch) -> Iterator:
        train = self.config.train
        if not self.adapter.recurrent:
            times, seats = np.nonzero(rollout.active)
            permutation = self.rng.permutation(len(times))
            for offset in range(0, len(times), train.minibatch):
                ids = permutation[offset:offset + train.minibatch]
                yield times[ids], seats[ids], np.ones(len(ids), dtype=bool), None
            return
        segments = []
        for seat, active in enumerate(rollout.active.T):
            boundaries = np.flatnonzero(rollout.done[:, seat]) + 1
            for first, last in zip(np.r_[0, boundaries], np.r_[boundaries, len(active)]):
                for begin in range(first, last, train.bptt):
                    end = min(begin + train.bptt, last)
                    if active[begin:end].any():
                        segments.append((first, begin, end, seat))
        order = self.rng.permutation(len(segments))
        batch = max(1, train.minibatch // train.bptt)
        for offset in range(0, len(order), batch):
            first, begin, end, seat = np.asarray([segments[i] for i in order[offset:offset + batch]]).T
            times = begin + np.arange(int((end - begin).max()))[:, None]
            active = times < end
            times = np.minimum(times, end - 1)
            seats = np.broadcast_to(seat, times.shape)
            yield times, seats, active & rollout.active[times, seats], (first, begin, seat)

    def _prefix_inputs(self, rollout, prefix):
        first, begin, seat = prefix
        lengths = begin - first
        eligible = np.flatnonzero(lengths)
        if not len(eligible):
            return None
        order = self.adapter.prefix_order(lengths[eligible])
        columns = eligible[order.seats.numpy()]
        index = first[columns] + order.times.numpy(), seat[columns]
        public, private = rollout.frames.columns

        def gather(fields, keys):
            return {key: to_device(fields[key][index], self.device) for key in keys}

        return (eligible, order, gather(public, self.adapter.prefix_public_fields),
                gather(private, self.adapter.prefix_private_fields) if self.critic is not None else None)

    def rehydrate(self, model, prefix, inputs, init_state, has_start, *, private=False):
        if prefix is None:
            return None
        first, _, seat = prefix
        hidden = self.adapter.initial(model, len(seat), self.device)
        carried = None
        if init_state is not None:
            carried = first == 0
            if carried.any():
                hidden[:, :, carried] = init_state[:, :, seat[carried]]
        if inputs is not None:
            eligible, order, public, privileged = inputs
            use_start = has_start and carried[eligible].any()
            start = hidden[:, :, eligible] if use_start else None
            hidden[:, :, eligible] = self.adapter.rehydrate(model, order, privileged if private else public, start)
        return hidden

    def train(self, opponents=(), *, record=None, historical_ratio=1.0):
        cfg, train, adapter = self.config.selfplay, self.config.train, self.adapter
        before = time.monotonic()
        self.net.train()
        prepare_update = getattr(adapter, "prepare_update", None)
        if prepare_update is not None:
            prepare_update(self.net, self.update)
        anchor = self.magnet.anchor
        if anchor is not None and hasattr(self.net, "slot_floor") and hasattr(anchor, "slot_floor"):
            anchor.slot_floor.copy_(self.net.slot_floor)
        old = None if self._fixed_slots else self.frozen()
        references = self.magnet.begin(self.net, self.update)
        warmup_uniform = cfg.magnet_warmup_uniform and self.update < cfg.magnet_warmup
        magnet_cfg = replace(cfg, magnet_mode="uniform") if warmup_uniform and cfg.magnet_mode != "none" else cfg
        alpha = (cfg.magnet_alpha if magnet_cfg is not cfg
                 else self.magnet.coefficient(self.update, self.anchor_kl))
        shape_w = self._shape_weight()
        prior = getattr(adapter, "prior", None) if cfg.prior_mode == "game_default" else None
        prior_kwargs = {"update": self.update} if prior is not None and _accepts_keyword(prior, "update") else {}
        use_barrier = cfg.exploration == "entropy_barrier" and not warmup_uniform
        game_barrier = getattr(adapter, "entropy_barrier", None) if use_barrier and not cfg.entropy_targets else None
        sampled_barrier = game_barrier is not None and _accepts_keyword(game_barrier, "actions")
        rnad = cfg.magnet_mode == "rnad" and cfg.rnad_mode == "reward_transform"
        rollout, auxiliary = self.collect(opponents, record=record,
                                          reference=references[0] if rnad and references else None,
                                          alpha=alpha, historical_ratio=historical_ratio)
        if self._fixed_slots:
            # The rollout learner already holds the pre-update policy for the SGD anchor.
            old = self._rollout_learner
        rollout.frames = RolloutFrames(rollout.frames)
        if cfg.league_mode == "mixed_league" and not adapter.recurrent:
            # Frozen weights survive the role switch. Graph-private activation pools do not.
            adapter.clear_actors(set())
        sampled_at = time.monotonic()
        base_lr = train.lr * scale(train.lr_schedule, self.update, train.lr_decay_updates,
                                   floor=train.lr_floor, hold=train.lr_hold_updates) * self.lr.factor
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                group["lr"] = base_lr
        minibatch_metrics, minibatch_fields, minibatch_sizes = [], [], []
        one_epoch_steps = sgd_steps = seen_samples = 0
        kl_sum, kl_early_stopped = 0.0, False
        mask_unselectable = getattr(adapter, "mask_unselectable", False)
        cache = (FrozenPolicyCache(rollout.active, train.minibatch, self.device)
                 if self.config.game == "cr" and self.device.type == "cuda" and train.epochs > 1 else None)
        cache_refs = not (cfg.magnet_mode.startswith("emagnet_") and cfg.magnet_ema_interval == "step")
        actor_start = rollout.init_hidden is not None and bool(rollout.init_hidden.abs().max() > 0)
        critic_start = rollout.init_critic is not None and bool(rollout.init_critic.abs().max() > 0)
        for epoch in range(train.epochs):
            replay = epoch > 0 and cache is not None and cache.storage is not None
            batches = self.batches(rollout)
            for batch_index, (times, seats, mask, prefix) in enumerate(batches, start=1):
                batch_n = int(mask.sum())
                if epoch == 0:
                    one_epoch_steps = batch_index
                index = (times, seats)
                public, private = adapter.rows(rollout.frames, times, seats, self.device)
                if adapter.recurrent:
                    selected = tuple(to_device(indices, self.device) for indices in np.nonzero(mask))
                    active_index = times[mask], seats[mask]
                else:
                    selected, active_index = slice(None), index

                def data(array):
                    return to_device(array[active_index], self.device)

                with torch.no_grad():
                    inputs = self._prefix_inputs(rollout, prefix) if prefix is not None else None
                    def actor_hidden(model):
                        return self.rehydrate(model, prefix, inputs, rollout.init_hidden, actor_start)

                    hidden = actor_hidden(self.net)
                    if not replay:
                        old_tree = adapter.forward(old, public, actor_hidden(old)).policy.at(selected)
                    refs = () if rnad or replay and cache_refs else tuple(
                        adapter.forward(m, public, actor_hidden(m)).policy.at(selected)
                        for m in references
                    )
                    if epoch == 0 and cache is not None and cache.filling:
                        cache.add(index, (old_tree, *refs) if cache_refs else (old_tree,))
                    critic_hidden = (self.rehydrate(self.critic, prefix, inputs, rollout.init_critic,
                                                    critic_start, private=True)
                                     if self.critic is not None else None)
                features = {"with_command_features": True} if cfg.cf_regret_weight and not adapter.recurrent else {}
                pred = adapter.forward(self.net, public, hidden, auxiliary=bool(train.auxiliary_weight), **features)
                current = pred.policy.at(selected)
                if replay:
                    old_tree, *cached_refs = cache.read(index, current)
                    if cache_refs:
                        refs = tuple(cached_refs)
                valid = current.legal[..., 1:].any(-1) if mask_unselectable else None
                choice_w = valid.float() if valid is not None else None
                choice_count = choice_w.sum() if choice_w is not None else None
                choice_denom = choice_count.clamp_min(1) if choice_count is not None else None

                def mean_choice(value):
                    return value.mean() if choice_w is None else (value * choice_w).sum() / choice_denom

                with torch.set_grad_enabled(train.anchor_beta > 0):
                    anchor_kl = mean_choice(sum(chain_kl(current, old_tree)))
                if train.kl_limit > 0:
                    if rollout.selectable is not None:
                        choice_n = np.count_nonzero(rollout.selectable[active_index])
                    else:
                        choice_n = int(choice_count) if choice_count is not None else batch_n
                    if choice_n:
                        next_kl_sum = kl_sum + float(anchor_kl.detach()) * choice_n
                        if sgd_steps and next_kl_sum / (seen_samples + choice_n) > train.kl_limit:
                            kl_early_stopped = True
                            if epoch == 0:
                                one_epoch_steps += sum(1 for _ in batches)
                            break
                        kl_sum = next_kl_sum
                        seen_samples += choice_n
                actions = data(rollout.actions)
                objective = None
                if rollout.search_targets is None:
                    objective = surrogates.objective(cfg, current, actions, data(rollout.logp), data(rollout.advantage))
                    policy_loss = mean_choice(objective.loss)
                else:
                    examples = [rollout.search_targets.get(key) for key in zip(*active_index)]
                    policy_loss = cfg.search_policy_weight * search_cross_entropy(current, examples)
                value_target = data(rollout.targets)
                actor_value_loss = F.binary_cross_entropy_with_logits(pred.value[selected], value_target)
                value_loss = actor_value_loss
                priv_value_loss = None
                q_loss = cf_loss = None
                if self.critic is not None:
                    privileged, command_logits = adapter.training_critic(self.critic, private, critic_hidden, pred)
                    if privileged is not None:
                        priv_value_loss = F.binary_cross_entropy_with_logits(privileged[selected], value_target)
                        value_loss = value_loss + priv_value_loss
                    if command_logits is not None:
                        q = command_logits[selected].sigmoid()
                        anchor = privileged if privileged is not None else pred.value
                        q_loss = regularizers.command_value_loss(q, current.legal, actions[:, 0],
                                                                 data(rollout.command_targets), anchor[selected].sigmoid())
                        cf_loss = regularizers.counterfactual_regret(current, q, cfg.beta_neurd)
                if rollout.shape_targets is not None and (shape_w > 0 or train.shape_decay_updates == 0):
                    value_loss = value_loss + F.smooth_l1_loss(pred.shape[selected], data(rollout.shape_targets))
                ema_kl = None
                if refs and cfg.magnet_mode.startswith("emagnet_"):
                    with torch.set_grad_enabled(cfg.magnet_mode == "emagnet_rev" and alpha != 0):
                        ema_kl = chain_kl(current, refs[0])
                magnet_loss = magnets.loss(magnet_cfg, current, refs, alpha, reverse_kl=ema_kl, mask=choice_w)
                entropy, shares = current.entropy(detach_weights=cfg.exploration == "entropy_barrier")
                loss = policy_loss + train.value_weight * value_loss + magnet_loss
                if train.anchor_beta > 0:
                    loss = loss + train.anchor_beta * anchor_kl
                if q_loss is not None:
                    loss = loss + q_loss + cfg.cf_regret_weight * cf_loss
                if cfg.exploration == "entropy_floor":
                    loss = loss + regularizers.entropy_floor(entropy, cfg.exploration_alpha)
                elif use_barrier:
                    if game_barrier is not None:
                        kwargs = {"actions": actions} if sampled_barrier else {}
                        loss = loss + game_barrier(current, cfg.exploration_alpha, **kwargs)
                    else:
                        loss = loss + regularizers.entropy_barrier(entropy, shares, self.config.entropy_minima(),
                                                                   cfg.exploration_alpha)
                aux_loss = None
                if train.auxiliary_weight:
                    aux_loss = adapter.auxiliary(pred, private, auxiliary, index, selected)
                    loss = loss + train.auxiliary_weight * aux_loss
                if prior is not None:
                    loss = loss + prior(self.net, current, old_tree, **prior_kwargs)
                for optimizer in self.optimizers:
                    optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(self.net.parameters(), train.grad_clip,
                                                      error_if_nonfinite=True)
                if self.critic_optimizer is not None:
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), train.grad_clip, error_if_nonfinite=True)
                for optimizer in self.optimizers:
                    optimizer.step()
                self.grad_steps += 1
                sgd_steps += 1
                self._advance_averages("step", self.grad_steps)
                with torch.no_grad():
                    values = dict(loss=loss, policy_loss=policy_loss, value_bce=value_loss,
                                  actor_value_bce=actor_value_loss,
                                  magnet_loss=magnet_loss, anchor_kl=anchor_kl,
                                  grad_norm=grad)
                    if priv_value_loss is not None:
                        values["priv_value_bce"] = priv_value_loss
                    if aux_loss is not None:
                        values["aux_loss"] = aux_loss
                        values.update(getattr(adapter, "last_aux_metrics", {}))
                    if q_loss is not None:
                        values.update(command_value_loss=q_loss, cf_regret_loss=cf_loss)
                    if ema_kl is not None:
                        values["emagnet_kl"] = mean_choice(sum(ema_kl))
                        values.update({f"emagnet_kl_{head}": mean_choice(kl)
                                       for head, kl in zip(adapter.head_names, ema_kl, strict=True)})
                    for head, ent, share in zip(adapter.head_names, entropy, shares, strict=True):
                        values[f"entropy_{head}"] = ent.mean()
                        values[f"cond_entropy_{head}"] = ent.mean() / share.mean().clamp_min(1e-6)
                    if hasattr(adapter, "extra_metrics"):
                        # A recurrent hook receives the original public sequence and the selected tree/actions.
                        values.update(adapter.extra_metrics(current, public, actions))
                    if objective is not None:
                        idle = adapter.idle(actions)
                        active_action = ~idle
                        if valid is not None:
                            idle = idle & valid
                            active_action = active_action & valid
                        values.update(clip_fraction=mean_choice(objective.clipped.float()),
                                      clip_idle=(objective.clipped & idle).sum(),
                                      clip_active=(objective.clipped & active_action).sum(), idle_count=idle.sum())
                    if choice_count is not None:
                        values["choice_count"] = choice_count
                    minibatch_sizes.append(batch_n)
                    minibatch_fields.append(tuple(values))
                    minibatch_metrics.append(torch.stack(tuple(values.values())))
            if epoch == 0 and cache is not None:
                cache.flush()
            if kl_early_stopped:
                break
        self.update += 1
        self._advance_averages("update", self.update)
        if prepare_update is not None:
            prepare_update(self.ema, self.update)
        self._refresh_stream()
        # Transfer diagnostics once. Preserve minibatch order, Python-double summation
        # and the separate denominators for idle and active clipping statistics.
        totals = defaultdict(lambda: [0.0, 0])
        measurements = iter(torch.cat(minibatch_metrics).cpu().tolist())
        for count, fields in zip(minibatch_sizes, minibatch_fields, strict=True):
            measured = {name: next(measurements) for name in fields}
            idle_count = int(measured.pop("idle_count", 0))
            choice_n = int(measured.pop("choice_count", count))
            for name, value in measured.items():
                if name == "clip_idle":
                    weight, contribution = idle_count, value
                elif name == "clip_active":
                    weight, contribution = choice_n - idle_count, value
                elif name == "clip_fraction":
                    weight, contribution = choice_n, value * choice_n
                else:
                    weighted = name in {"policy_loss", "anchor_kl", "magnet_loss"} or name.startswith("emagnet_kl")
                    weight = (choice_n or count) if weighted else count
                    contribution = value * weight
                if weight and not math.isnan(value):
                    totals[name][0] += contribution
                    totals[name][1] += weight
        result = {key: value / weight for key, (value, weight) in totals.items()}
        if mask_unselectable:
            result.setdefault("clip_fraction", 0.0)
        result["policy_entropy"] = sum(result[f"entropy_{head}"] for head in adapter.head_names)
        self.anchor_kl = result["anchor_kl"]
        allow_up = not (cfg.magnet_mode not in {"none", "uniform"} and self.update <= cfg.magnet_warmup)
        if train.kl_limit > 0:
            early_down = kl_early_stopped and sgd_steps < 0.85 * max(1, one_epoch_steps)
            allow_up = allow_up and not kl_early_stopped and rollout.stats.get("at_cap", 0.0) <= 0.15
            self.lr.observe(self.anchor_kl, allow_up=allow_up, early_stopped=early_down)
        else:
            self.lr.observe(self.anchor_kl, allow_up=allow_up)
        finished_at = time.monotonic()
        sample_s = sampled_at - before
        train_s = finished_at - sampled_at
        total_s = max(1e-6, finished_at - before)
        live_env_steps = (len(rollout.frames) * self.config.environment.games
                          if not adapter.fixed_episode_batch
                          else int(((~np.maximum.accumulate(rollout.done, axis=0)) | rollout.done).sum()) // 2)
        extra = dict(update=self.update, lr=base_lr, lr_factor=self.lr.factor, magnet_alpha=alpha, sgd_steps=sgd_steps,
                     sgd_completion=float(sgd_steps / max(1, train.epochs * max(1, one_epoch_steps))),
                     sample_seconds=sample_s, train_seconds=train_s,
                     env_steps_per_sec=live_env_steps / total_s)
        if train.shape_weight > 0:
            extra["shape_weight_eff"] = float(shape_w)
        if hasattr(adapter, "schedule_metrics"):
            extra.update(adapter.schedule_metrics(self.net, self.update - 1))
        if train.kl_limit > 0:
            extra["kl_early_stopped"] = float(kl_early_stopped)
        if self.device.type == "cuda":
            extra["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        return dict(result, **rollout.stats, **extra)

    def state(self):
        return dict(scope=self.scope, seed=self.seed, update=self.update, grad_steps=self.grad_steps, policy=self.policy(),
                    network=cpu_state(self.net.state_dict()),
                    critic=cpu_state(self.critic.state_dict()) if self.critic is not None else None,
                    optimizer=cpu_state(self.optimizer.state_dict()),
                    critic_optimizer=(cpu_state(self.critic_optimizer.state_dict())
                                      if self.critic_optimizer is not None else None),
                    magnet=self.magnet.state_dict(),
                    rng=self.rng.bit_generator.state, generator=self.generator.get_state(),
                    lr=self.lr.factor, anchor_kl=self.anchor_kl)

    def restore(self, payload):
        verify_policy(payload["policy"], self.adapter)
        self.reset(payload["scope"], payload["seed"], payload["policy"], reuse_initial=True, keep_stream=True)
        self.net.load_state_dict(payload["network"])
        if self.critic is not None:
            self.critic.load_state_dict(payload["critic"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if self.critic_optimizer is not None:
            self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.magnet.restore(payload["magnet"])
        self.rng.bit_generator.state = payload["rng"]
        self.generator.set_state(payload["generator"])
        self.update = payload["update"]
        self.grad_steps = payload["grad_steps"]
        self.lr.factor, self.anchor_kl = payload["lr"], payload["anchor_kl"]
        self._refresh_stream()
