"""Complete CR episode collection and stateless on-policy epochs."""

from collections import OrderedDict, defaultdict
from dataclasses import replace
import math
import shutil
from pathlib import Path
import time
from typing import Iterator

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..config import Config
from ..games.cr.adapter import Adapter, initial_frame_state
from ..games.cr.privileged_critic import SHAPE_BOUND, VALUE_CONTRACT, paired_values
from ..games.base import GameAdapter, MetricRatio, RolloutBatch, RolloutFrames, to_device
from ..provenance import cpu_state, load
from . import magnets, regularizers, returns, surrogates
from .action_space import chain_kl, chosen
from .frozen_cache import FrozenPolicyCache
from .league import MainMixture, resident_roster
from .recurrent import RecurrentBatches, is_boundary
from .schedules import KLAdaptiveLR, scale

CHECKPOINT_VERSION = 3
POLICY_KINDS = ("crrl-policy", "splab-policy")

class _RolloutTransfers:
    """Stage actor outputs by contiguous row ranges, then wait once before stepping."""

    def __init__(self, device, rows, heads, *, behavior, shaping, values=True):
        fields = dict(actions=((rows, heads), torch.int64), logp=((rows, heads), torch.float32))
        if values:
            fields["value"] = ((rows,), torch.float32)
        if behavior:
            fields["behavior"] = fields["logp"]
        if shaping:
            fields["shape"] = ((rows,), torch.float32)
        self.device = device
        self.host = {key: torch.empty(size, dtype=dtype, pin_memory=device.type == "cuda")
                     for key, (size, dtype) in fields.items()}
        self.arrays = {key: value.numpy() for key, value in self.host.items()}

    def send(self, key, positions, value):
        self.host[key][positions].copy_(value, non_blocking=True)

    def wait(self):
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()


def device_generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def native_seed(rng):
    return int(rng.integers(0, 2 ** 31))


def take_fields(fields, index):
    return {name: value[index] for name, value in fields.items()}


def initialized(adapter, seed, factory):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = factory()
    return model.to(adapter.device) if model is not None else None


def verify_policy(payload: dict, adapter, *, initialization=False, evaluation=False) -> Config:
    if payload.get("version") != CHECKPOINT_VERSION or payload.get("kind") not in POLICY_KINDS:
        raise ValueError("Expected a current CRRL policy checkpoint")
    source = Config.from_dict(payload["config"])
    if payload.get("signature") != source.signature():
        raise ValueError("Checkpoint policy signature differs from its configuration")
    if not evaluation and source.signature() != adapter.config.signature():
        raise ValueError("Checkpoint policy architecture or prior differs from the configured policy")
    expected = (adapter.model_identity_for(source) if evaluation and hasattr(adapter, "model_identity_for")
                else adapter.model_identity())
    if payload.get("model_identity") != expected:
        raise ValueError("Checkpoint model observation or vocabulary differs from the simulator")
    identity = payload["identity"]
    environment = source.environment
    if (identity.get("model") != payload["model_identity"] or identity.get("deck") != environment.deck
            or identity.get("pool") != environment.pool):
        raise ValueError("Checkpoint run identity differs from its configuration")
    if not (initialization or evaluation) and identity != adapter.identity():
        raise ValueError("Checkpoint run identity differs from the configured environment")
    return source


def reduce_minibatch_metrics(minibatch_sizes, minibatch_fields, minibatch_metrics):
    # Transfer diagnostics once. Preserve minibatch order, Python-double summation
    # and the separate denominators for idle and active clipping statistics.
    totals = defaultdict(lambda: [0.0, 0])
    measurements = iter(torch.cat(minibatch_metrics).cpu().tolist())
    total_choice_n = 0
    for count, (fields, ratios) in zip(minibatch_sizes, minibatch_fields, strict=True):
        measured = {name: next(measurements) for name in fields}
        idle_count = int(measured.pop("idle_count", 0))
        choice_n = int(measured.pop("choice_count", count))
        total_choice_n += choice_n
        for name in ratios:
            numerator, support = next(measurements), next(measurements)
            if support and math.isfinite(numerator):
                totals[name][0] += numerator
                totals[name][1] += support
        for name, value in measured.items():
            if name in ("clip_idle", "clip_directional_idle"):
                weight, contribution = idle_count, value
            elif name in ("clip_active", "clip_directional_active"):
                weight, contribution = choice_n - idle_count, value
            elif name == "clip_fraction":
                weight, contribution = choice_n, value * choice_n
            else:
                weighted = (name in {"policy_loss", "anchor_kl", "magnet_loss", "cap_wait_loss", "cf_regret_loss"}
                            or name.startswith("emagnet_kl"))
                weight = choice_n if weighted else count
                contribution = value * weight
            if weight and not math.isnan(value):
                totals[name][0] += contribution
                totals[name][1] += weight
    result = {key: value / weight for key, (value, weight) in totals.items()}
    for group in ("easy", "hard"):
        key = f"aux_cycle_acc_{group}"
        if key in totals:
            result[f"aux_cycle_{group}_support"] = int(totals[key][1])
    return result, total_choice_n


class Trainer:
    def __init__(self, config: Config, folder: Path, adapter: GameAdapter | None = None):
        self.config, self.folder = config, folder
        self.device = torch.device(config.run.device)
        self.adapter = adapter if adapter is not None else Adapter(config, self.device)
        seed = config.run.seed
        self.net = initialized(self.adapter, seed, self.adapter.model)
        self.critic = initialized(self.adapter, seed + 1, self.adapter.critic)
        factory = getattr(self.adapter, "privileged_critic", None)
        self.privileged_critic = initialized(self.adapter, seed + 2, factory) if factory else None
        self.ema = self.frozen()
        self._opponents = OrderedDict()
        self._fixed_slots = config.train.cuda_graph and self.device.type == "cuda"
        self._rollout_learner: nn.Module | None = None
        self._opponent_slots: list[nn.Module] = []
        self._slot_paths: list[Path | None] = []
        self._slot_last_used: list[int] = []
        self._slot_tick = 0
        self._episode_session = None
        self._stale_magnets: set[Path] = set()
        self._retired_scopes: set[str] = set()
        self.reset("learner", seed, None, reuse_initial=True)

    def close(self):
        if self._episode_session is not None:
            self._episode_session.close()
        if hasattr(self.adapter, "clear_actors"):
            self.adapter.clear_actors(set())
        self._opponents.clear()
        self._opponent_slots.clear()
        self._slot_paths.clear()
        self._slot_last_used.clear()
        self._rollout_learner = None

    def frozen(self):
        return magnets.frozen_copy(self.net)

    def reset(self, scope, seed, weights, *, reuse_initial=False):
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
        if self.privileged_critic is not None and not reuse_initial:
            initial = initialized(self.adapter, seed + 2, self.adapter.privileged_critic)
            self.privileged_critic.load_state_dict(initial.state_dict())
        train = self.config.train
        optimizer_kwargs = dict(lr=train.lr, eps=1e-5, weight_decay=train.weight_decay,
                                fused=self.device.type == "cuda")
        self.optimizer = torch.optim.AdamW(self.net.parameters(), **optimizer_kwargs)
        self.critic_optimizer = (torch.optim.AdamW(self.critic.parameters(), **optimizer_kwargs)
                                 if self.critic is not None else None)
        self.optimizers = (self.optimizer, self.critic_optimizer) if self.critic_optimizer else (self.optimizer,)
        if self.privileged_critic is not None:
            self.privileged_optimizer = torch.optim.AdamW(
                self.privileged_critic.parameters(), **{**optimizer_kwargs, "lr": train.critic_lr})
            self.privileged_steps = 0
            self.privileged_rng = np.random.default_rng([seed, 0xC8171C])
        self.scope, self.seed, self.update = scope, seed, 0
        self.grad_steps = 0
        if hasattr(self.adapter, "prepare_update"):
            self.adapter.prepare_update(self.net, self.update)
            self.adapter.prepare_update(self.ema, self.update)
        self.rng = np.random.default_rng(seed)
        self.generator = device_generator(seed + 1)
        self.lr = KLAdaptiveLR(train.kl_target, low=train.kl_target_low, high=train.kl_target_high,
                               up=train.kl_lr_up, down=train.kl_lr_down,
                               min_scale=train.lr_scale_min, max_scale=train.lr_scale_max)
        self.anchor_kl = 0.0
        if hasattr(self, "magnet"):
            self._stale_magnets.update(self.magnet.stale)
        self.magnet = magnets.Magnet(self.config.selfplay, self.folder / "magnets" / scope, self.frozen)
        if not self._fixed_slots:
            self.adapter.clear_actors({self.net})
    def retire_scope(self, scope):
        self._retired_scopes.add(scope)

    def checkpoint_committed(self):
        self._stale_magnets.update(self.magnet.stale)
        for file in self._stale_magnets:
            file.unlink(missing_ok=True)
        self._stale_magnets.clear()
        self.magnet.stale.clear()
        for scope in self._retired_scopes:
            folder = self.folder / "magnets" / scope
            if folder.is_dir():
                shutil.rmtree(folder)
        self._retired_scopes.clear()

    def policy(self, *, update=None):
        return dict(version=CHECKPOINT_VERSION, kind="crrl-policy",
                    update=self.update if update is None else update, signature=self.config.signature(),
                    identity=self.adapter.identity(), model_identity=self.adapter.model_identity(),
                    config=self.config.serializable(),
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
        opponents = resident_roster(opponents, limit, self.rng)
        if self._fixed_slots:
            return opponents, self._slot_roster([item.file for item in opponents], limit)
        models = [self.net]
        for item in opponents:
            models.append(self._load_opponent(item.file, limit))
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
        live = np.ones(rows, dtype=bool)
        vtrace = train.use_vtrace or train.behavior_temperature != 1
        behavior_terms = []
        if mixture is not None:
            mixture = mixture.resident(self.config.selfplay.active_opponents, self.rng)
            opponents = mixture.pfsp + mixture.exploiters
        opponents, models = self.roster(opponents)
        shape_w = self._shape_weight()
        privileged = self.privileged_critic is not None
        shaping = shape_w > 0 or privileged
        assignment = np.zeros(rows, dtype=np.int64)
        mixture_counts = self.assign(np.arange(games), assignment, mixture or opponents, historical_ratio)
        seat_opponents = [None if label == 0 else opponents[label - 1].file for label in assignment]
        seat_groups = tuple(np.flatnonzero(assignment == label) for label in range(len(models)))
        act_group = getattr(adapter, "act_group", None)
        actions_only_opponents = self.config.selfplay.league_mode == "pfsp" and not vtrace and reference is None
        seed = native_seed(self.rng)
        if self._episode_session is None:
            self._episode_session = adapter.training_session(games, seed, shaping=shaping)
        else:
            self._episode_session.reset_episode(seed, shaping=shaping)
        session = self._episode_session
        frames, actions, terms, probs, scores, ends, active = [], [], [], [], [], [], []
        shape_values, shape_rewards, rnad_rewards, cap_exposures = [], [], [], []
        completed = []
        transfers = _RolloutTransfers(self.device, rows, len(adapter.head_names),
                                      behavior=vtrace, shaping=shape_w > 0 and not privileged,
                                      values=not privileged)
        memory = initial_frame_state(self.net, rows, self.device)
        reference_memory = initial_frame_state(reference, rows, self.device)
        boundaries = {} if memory is not None else None
        for t in range(adapter.max_steps):
            frame = session.observe(training=True, defer_targets=True)
            frames.append(frame)
            active.append(live & (assignment == 0))
            if memory is not None and is_boundary(t, train.recurrent_chunk_len, train.recurrent_burn_in):
                boundaries[t] = memory.clone()
            step_actions = np.zeros((rows, len(adapter.head_names)), dtype=np.int64)
            logp = np.zeros_like(step_actions, dtype=np.float32)
            value = np.zeros(rows, dtype=np.float32)
            shape = np.zeros(rows, dtype=np.float32) if shape_w > 0 else None
            behavior = np.zeros_like(logp) if vtrace else None
            staged = []
            seen_actors = set()
            offset = 0
            for label, (model, group) in enumerate(zip(models, seat_groups, strict=True)):
                seats = group[live[group]]
                if not len(seats):
                    continue
                if self._fixed_slots and model in seen_actors:
                    # A duplicate roster entry can reuse the same pinned actor input.
                    transfers.wait()
                if self._fixed_slots:
                    seen_actors.add(model)
                if act_group is None:
                    out = adapter.act(model, take_fields(frame.public, seats), self.generator,
                                      train.behavior_temperature)
                else:
                    if memory is None:
                        out = act_group(model, frame.public, seats, self.generator, train.behavior_temperature)
                    else:
                        out = act_group(model, frame.public, seats, self.generator, train.behavior_temperature,
                                        frame_state=memory[seats])
                        memory[seats] = out.frame_state
                positions = slice(offset, offset + len(seats))
                offset += len(seats)
                transfers.send("actions", positions, out.actions)
                keep_stats = label == 0 or not actions_only_opponents
                has_behavior = keep_stats and vtrace and out.behavior_logp is not None
                has_shape = not privileged and keep_stats and shape is not None and out.shape is not None
                if keep_stats:
                    transfers.send("logp", positions, out.logp)
                    if not privileged:
                        transfers.send("value", positions, out.value)
                if has_behavior:
                    transfers.send("behavior", positions, out.behavior_logp)
                if has_shape:
                    transfers.send("shape", positions, out.shape)
                staged.append((seats, positions, keep_stats, has_behavior, has_shape))
            # The simulator still holds the pre-action frame. Pack training-only
            # inputs while the actor forwards and output copies are in flight.
            session.record_targets(frame)
            transfers.wait()
            result_fields = transfers.arrays
            for seats, positions, keep_stats, has_behavior, has_shape in staged:
                step_actions[seats] = result_fields["actions"][positions]
                if not keep_stats:
                    continue
                logp[seats] = result_fields["logp"][positions]
                if vtrace:
                    behavior[seats] = result_fields["behavior"][positions] if has_behavior else logp[seats]
                if not privileged:
                    value[seats] = result_fields["value"][positions]
                if has_shape:
                    shape[seats] = result_fields["shape"][positions]
            if vtrace:
                behavior_terms.append(behavior)
            if reference is not None:
                log_ratio = to_device(logp.sum(-1), self.device)
                if reference_memory is None:
                    obs = {k: to_device(v, self.device) for k, v in frame.public.items()}
                    action = to_device(step_actions, self.device)
                    pred = adapter.forward(reference, obs)
                    log_ratio = log_ratio - pred.policy.selected(action)[0].sum(-1).reshape(-1)
                else:
                    seats = np.flatnonzero(live)
                    policy, state = adapter.replay_frame(reference, frame.public, seats, reference_memory[seats],
                                                         policy=True)
                    reference_memory[seats] = state
                    action = to_device(step_actions[seats], self.device)
                    log_ratio[seats] -= policy.selected(action)[0].sum(-1)
                delta = log_ratio.reshape(-1, 2)
                difference = delta[:, 0] - delta[:, 1]
                rnad_rewards.append((-alpha * torch.stack((difference, -difference), -1)
                                     .reshape(-1)).cpu().numpy() * live)
            actions.append(step_actions)
            terms.append(logp)
            probs.append(value)
            if shape_w > 0:
                shape_values.append(shape)
            result = session.step(step_actions)
            ends.append(result.done.repeat(2))
            if memory is not None and result.done.any():
                memory[ends[-1]] = 0
                if reference_memory is not None:
                    reference_memory[ends[-1]] = 0
            if result.cap_wait_exposure is not None:
                cap_exposures.append(result.cap_wait_exposure)
            match_score = np.column_stack((result.score, 1 - result.score))
            scores.append((match_score * result.done[:, None]).reshape(-1))
            if shaping:
                shape_rewards.append(result.reward)
            for game in np.flatnonzero(result.done):
                completed.append(float(match_score[game, 0]))
                opp_path = seat_opponents[2 * game] or seat_opponents[2 * game + 1]
                if opp_path is not None and record is not None:
                    learner_seat = int(seat_opponents[2 * game] is not None)
                    record(opp_path.name, float(match_score[game, learner_seat]))
            live &= ~ends[-1]
            if not live.any():
                break
        else:
            raise RuntimeError(f"CR match exceeded {adapter.max_steps} decisions")
        probs.append(np.zeros(rows, dtype=np.float32))
        if shape_w > 0:
            shape_values.append(np.zeros(rows, dtype=np.float32))
        active, ends = np.stack(active), np.stack(ends)
        live_frames = (~np.maximum.accumulate(ends, axis=0)) | ends
        auxiliary = session.target_collector.targets(live_frames) if train.auxiliary_weight else {}
        margin_targets = None
        if privileged:
            frames = RolloutFrames(frames)
            value, margin_value, shape_value = self.value_bootstrap(frames, live_frames)
            if train.auxiliary_weight:
                auxiliary["aux_privileged_win"] = value[:-1]
        else:
            value = np.stack(probs)
        actions_arr = np.stack(actions)
        mask_unselectable = getattr(adapter, "mask_unselectable", False)
        choice_active = active
        selectable = None
        if mask_unselectable:
            selectable = np.stack([adapter.selectable_mask(frame.public) for frame in frames])
            choice_active = active & selectable
        adv_floor = 1e-6 if mask_unselectable else 1e-5

        def action_lambdas(pair):
            return np.where(adapter.idle(actions_arr), *pair).astype(np.float32)

        win_rewards = np.stack(scores)
        old_logp = np.stack(terms)
        behavior_logp = np.stack(behavior_terms) if vtrace else None
        correction = None
        if vtrace:
            # A simultaneous transition depends on both seats' actions.
            # Both target actors use unit temperature, including frozen seats.
            def joint(logp):
                pair_logp = logp.reshape(len(ends), games, 2, -1).sum(axis=(2, 3), dtype=np.float64)
                return pair_logp.repeat(2, axis=1)

            correction = dict(log_pi=joint(old_logp), log_mu=joint(behavior_logp),
                              rho_bar=train.vtrace_rho_bar, c_bar=train.vtrace_c_bar)

        def estimates(values, rewards, gamma=1.0, *, policy_lam=train.lambda_a, target_lam=train.lambda_v):
            return returns.policy_estimates(values, rewards, ends, choice_active, policy_lam=policy_lam,
                                            target_lam=target_lam, gamma=gamma, floor=adv_floor,
                                            correction=correction)

        policy_lam = train.lambda_a
        if train.event_lambdas and not vtrace:
            policy_lam = action_lambdas(train.event_lambdas)
        targets, advantage = estimates(value, win_rewards, policy_lam=policy_lam)
        shape_targets = None
        if privileged:
            margin = np.column_stack((session.margin, -session.margin)).reshape(-1)
            margin_targets, _ = estimates(margin_value, ends * margin)
            valid = live_frames
            if (not np.all((targets[valid] >= -1e-6) & (targets[valid] <= 1 + 1e-6))
                    or not np.all(np.abs(margin_targets[valid]) <= 1 + 1e-6)):
                raise ValueError("PrivilegedCritic terminal targets outside their bounded support")
            targets = targets.clip(0, 1)
        if shaping:
            pair = getattr(adapter, "shape_event_lambdas", ())
            shape_lambdas = {}
            if pair and not vtrace:
                shape_lam = action_lambdas(pair)
                shape_lambdas = dict(policy_lam=shape_lam, target_lam=shape_lam)
            shape_targets, shape_adv = estimates(
                shape_value if privileged else np.stack(shape_values),
                np.stack(shape_rewards), train.shape_gamma, **shape_lambdas)
            advantage += shape_w * shape_adv
            if not privileged and not vtrace and choice_active.any() and (mask_unselectable or train.shape_decay_updates > 0):
                advantage = returns.normalize(advantage, choice_active, floor=adv_floor)
        if rnad_rewards:
            zero = np.zeros_like(value)
            rewards = np.stack(rnad_rewards)
            if vtrace:
                advantage += returns.vtrace_returns(zero, rewards, ends, lam=train.lambda_a, **correction)[1]
            else:
                advantage += returns.lambda_returns(zero, rewards, ends, train.lambda_a)
        stats = dict(episodes=len(completed), decisions=int(active.sum()),
                     selectable_decisions=int(choice_active.sum()))
        if completed:
            stats["draw_rate"] = float(np.mean([s == 0.5 for s in completed]))
        if mixture:
            stats.update(zip(("selfplay_games", "pfsp_games", "exploiter_games"), map(int, mixture_counts)))
        cap_exposure = np.stack(cap_exposures) if cap_exposures else None
        if cap_exposure is not None:
            paid = (cap_exposure > 0) & adapter.idle(actions_arr) & choice_active
            stats["cap_wait_paid_rate"] = float(paid.sum() / max(1, choice_active.sum()))
        rollout = RolloutBatch(frames, actions_arr, old_logp, value, advantage, targets, ends, active,
                               stats, shape_targets, behavior_logp, selectable=selectable,
                               cap_wait_exposure=cap_exposure, scores=win_rewards.sum(axis=0),
                               margin_targets=margin_targets, frame_boundaries=boundaries)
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
                rollout.command_importance = returns.command_importance(old_logp, behavior_logp)
        return rollout, auxiliary

    def value_bootstrap(self, frames, live):
        times, seats = np.nonzero(live)
        values = tuple(np.zeros((len(live), live.shape[1]), np.float32) for _ in range(3))
        model = self.privileged_critic.eval()
        size = self.config.train.critic_minibatch
        for offset in range(0, len(times), size):
            batch = slice(offset, offset + size)
            index = times[batch], seats[batch]
            z, public = frames.value_rows(index, self.device, compact=self.config.train.compact_learner_entities)
            for dest, estimate in zip(values, model.expected(self.adapter.value_prediction(model, z, public)), strict=True):
                dest[index] = estimate.cpu().numpy()
        if any(not np.isfinite(x[live]).all() for x in values):
            raise ValueError("Non-finite PrivilegedCritic bootstrap")
        projected = paired_values(values)
        return tuple(np.pad(np.where(live, value, 0), ((0, 1), (0, 0))) for value in projected)

    def train_privileged(self, rollout):
        train, model = self.config.train, self.privileged_critic.train()
        times, seats = np.nonzero(rollout.active)
        totals = torch.zeros(3, device=self.device)
        steps = 0
        for _ in range(train.critic_epochs):
            order = self.privileged_rng.permutation(len(times))
            for offset in range(0, len(times), train.critic_minibatch):
                ids = order[offset:offset + train.critic_minibatch]
                index = times[ids], seats[ids]
                private, public = rollout.frames.value_rows(index, self.device, compact=train.compact_learner_entities)
                logits = self.adapter.value_prediction(model, private, public)
                losses = model.losses(logits, *(to_device(target[index], self.device)
                                                  for target in (rollout.targets, rollout.margin_targets,
                                                                 rollout.shape_targets)))
                loss = (train.value_weight * losses[0] + train.critic_margin_weight * losses[1]
                        + train.critic_shape_weight * losses[2])
                self.privileged_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train.grad_clip, error_if_nonfinite=True)
                self.privileged_optimizer.step()
                totals += torch.stack(losses).detach() * len(ids)
                steps += 1
        self.privileged_steps += steps
        win, margin, shape = (totals / (len(times) * train.critic_epochs)).cpu().tolist()
        return dict(critic_win_bce=win, critic_margin_ce=margin, critic_shape_ce=shape,
                    critic_shape_clip_rate=float((np.abs(rollout.shape_targets[rollout.active]) > SHAPE_BOUND).mean()),
                    critic_sgd_steps=steps, critic_lr=train.critic_lr)

    def batches(self, rollout: RolloutBatch) -> Iterator:
        train = self.config.train
        times, seats = np.nonzero(rollout.active)
        permutation = self.rng.permutation(len(times))
        for offset in range(0, len(times), train.minibatch):
            ids = permutation[offset:offset + train.minibatch]
            yield times[ids], seats[ids]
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
        use_barrier = cfg.exploration == "entropy_barrier" and not warmup_uniform
        rnad = cfg.magnet_mode == "rnad" and cfg.rnad_mode == "reward_transform"
        rollout, auxiliary = self.collect(opponents, record=record,
                                          reference=references[0] if rnad and references else None,
                                          alpha=alpha, historical_ratio=historical_ratio)
        if self._fixed_slots:
            # The rollout learner already holds the pre-update policy for the SGD anchor.
            old = self._rollout_learner
        if not isinstance(rollout.frames, RolloutFrames):
            rollout.frames = RolloutFrames(rollout.frames)
        if cfg.league_mode == "mixed_league":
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
        recurrent = None
        frame_reference_s = frame_refresh_s = 0.0
        frame_refreshes = 0
        if rollout.frame_boundaries is not None:
            start = time.monotonic()
            recurrent = RecurrentBatches(adapter, rollout, train, old, () if rnad else references)
            frame_reference_s = time.monotonic() - start
        cache = (FrozenPolicyCache(rollout.active, train.minibatch, self.device)
                 if recurrent is None and self.device.type == "cuda" and train.epochs > 1 else None)
        cache_refs = not (cfg.magnet_mode.startswith("emagnet_") and cfg.magnet_ema_interval == "step")
        prepare_inputs = getattr(self.net, "prepare_inputs", None)
        forward_policy = getattr(adapter, "forward_policy", None)
        if forward_policy is None:
            def forward_policy(model, public):
                return adapter.forward(model, public).policy
        for epoch in range(train.epochs):
            replay = epoch > 0 and cache is not None and cache.storage is not None
            if recurrent is not None:
                if epoch:
                    start = time.monotonic()
                    recurrent.refresh(self.net)
                    frame_refresh_s += time.monotonic() - start
                    frame_refreshes += 1
                batches = recurrent.batches(self.rng)
            else:
                batches = self.batches(rollout)
            for batch_index, batch in enumerate(batches, start=1):
                if recurrent is not None:
                    index, public, private, pred, frozen = recurrent.predict(
                        self.net, batch, auxiliary=bool(train.auxiliary_weight),
                        command_features=bool(cfg.cf_regret_weight))
                    old_tree, *refs = frozen
                else:
                    index = batch
                    public, private = adapter.rows(rollout.frames, *index, self.device)
                    if prepare_inputs is not None and not replay:
                        public = prepare_inputs(public)
                    with torch.no_grad():
                        if not replay:
                            old_tree = forward_policy(old, public)
                        refs = ()
                        if not rnad and not (replay and cache_refs):
                            refs = tuple(forward_policy(model, public) for model in references)
                        if epoch == 0 and cache is not None and cache.filling:
                            cache.add(index, (old_tree, *refs) if cache_refs else (old_tree,))
                    pred = adapter.forward(self.net, public, auxiliary=bool(train.auxiliary_weight),
                                           with_command_features=bool(cfg.cf_regret_weight))
                times, seats = index
                batch_n = len(times)
                if epoch == 0:
                    one_epoch_steps = batch_index

                def data(array):
                    return to_device(array[index], self.device)

                current = pred.policy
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
                    anchor_parts = chain_kl(current, old_tree)
                    anchor_kl = mean_choice(sum(anchor_parts))
                if train.kl_limit > 0:
                    if rollout.selectable is not None:
                        choice_n = np.count_nonzero(rollout.selectable[index])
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
                objective = surrogates.objective(cfg, current, actions, data(rollout.logp), data(rollout.advantage))
                policy_loss = mean_choice(objective.loss)
                value_target = data(rollout.targets)
                actor_value_loss = (F.binary_cross_entropy_with_logits(pred.value, value_target)
                                    if self.privileged_critic is None else None)
                value_loss = actor_value_loss
                q_loss = cf_loss = None
                if self.critic is not None:
                    q = adapter.training_critic(self.critic, private, pred).sigmoid()
                    anchor_value = (pred.value.sigmoid() if self.privileged_critic is None
                                    else data(rollout.values[:-1]))
                    importance = (data(rollout.command_importance)
                                  if rollout.command_importance is not None else None)
                    q_loss = regularizers.command_value_loss(q, current.legal, actions[:, 0],
                                                             data(rollout.command_targets), anchor_value,
                                                             importance=importance)
                    cf_loss = regularizers.counterfactual_regret(current, q, cfg.beta_neurd, mask=choice_w)
                if (self.privileged_critic is None and rollout.shape_targets is not None
                        and (shape_w > 0 or train.shape_decay_updates == 0)):
                    value_loss = value_loss + F.smooth_l1_loss(pred.shape, data(rollout.shape_targets))
                ema_kl = None
                if refs and cfg.magnet_mode.startswith("emagnet_"):
                    with torch.set_grad_enabled(cfg.magnet_mode == "emagnet_rev" and alpha != 0):
                        ema_kl = chain_kl(current, refs[0])
                magnet_loss = magnets.loss(magnet_cfg, current, refs, alpha, reverse_kl=ema_kl, mask=choice_w)
                with torch.set_grad_enabled(use_barrier or cfg.exploration == "entropy_floor"):
                    conditional_entropies = current.conditional_entropies()
                    entropy, shares = current.entropy(detach_weights=cfg.exploration == "entropy_barrier",
                                                      conditional=conditional_entropies)
                loss = (policy_loss + magnet_loss if value_loss is None
                        else policy_loss + train.value_weight * value_loss + magnet_loss)
                cap_loss = None
                if rollout.cap_wait_exposure is not None:
                    exposure = data(rollout.cap_wait_exposure)
                    if train.cap_wait_mode == "log_play":
                        penalty = regularizers.cap_wait_log_play_penalty(current, exposure, train.cap_wait_cost_per_second)
                    else:
                        penalty = regularizers.cap_wait_penalty(current.cmd[..., 0], exposure, train.cap_wait_cost_per_second)
                    cap_loss = mean_choice(penalty)
                    loss = loss + cap_loss
                if train.anchor_beta > 0:
                    loss = loss + train.anchor_beta * anchor_kl
                if q_loss is not None:
                    loss = loss + q_loss + cfg.cf_regret_weight * cf_loss
                if cfg.exploration == "entropy_floor":
                    loss = loss + regularizers.entropy_floor(entropy, cfg.exploration_alpha, mask=choice_w)
                elif use_barrier:
                    loss = loss + regularizers.entropy_barrier(entropy, shares, self.config.entropy_minima(),
                                                               cfg.exploration_alpha, mask=choice_w)
                aux_loss = None
                if train.auxiliary_weight:
                    aux_loss = adapter.auxiliary(pred, private, auxiliary, index, slice(None))
                    loss = loss + train.auxiliary_weight * aux_loss
                if prior is not None:
                    loss = loss + prior(self.net, current, old_tree, update=self.update)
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
                    values = dict(loss=loss, policy_loss=policy_loss, magnet_loss=magnet_loss,
                                  anchor_kl=anchor_kl, grad_norm=grad)
                    if value_loss is not None:
                        values.update(value_bce=value_loss, actor_value_bce=actor_value_loss)
                    if cap_loss is not None:
                        values["cap_wait_loss"] = cap_loss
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
                        values[f"cond_entropy_{head}"] = (MetricRatio(ent.sum(), share.sum()) if valid is None
                                                         else MetricRatio((ent * choice_w).sum(), (share * choice_w).sum()))
                    if hasattr(adapter, "branch_metrics"):
                        values.update(adapter.branch_metrics(current, old_tree, anchor_parts, entropy, shares, choice_w))
                    if hasattr(adapter, "extra_metrics"):
                        values.update(adapter.extra_metrics(current, public, actions,
                                                            conditional_entropies=conditional_entropies))
                    idle = adapter.idle(actions)
                    active_action = ~idle
                    if valid is not None:
                        idle = idle & valid
                        active_action = active_action & valid
                    values.update(clip_fraction=mean_choice(objective.clipped.float()),
                                  clip_idle=(objective.clipped & idle).sum(),
                                  clip_active=(objective.clipped & active_action).sum(), idle_count=idle.sum())
                    if objective.directional is not None:
                        values.update(clip_directional_idle=(objective.directional & idle).sum(),
                                      clip_directional_active=(objective.directional & active_action).sum())
                    if objective.branch_stops is not None:
                        prefix = "neurd_gate" if objective.ratio_capped is not None else "clip_directional"
                        for i, name in enumerate(adapter.head_names):
                            support = idle | active_action
                            if i:
                                support = support & chosen(current.heads[i - 1].active, actions[..., 0])
                            values[f"{prefix}_{name}"] = MetricRatio(
                                (objective.branch_stops[..., i] & support).sum(), support.sum())
                    if objective.ratio_capped is not None:
                        values["neurd_ratio_cap"] = MetricRatio((objective.ratio_capped & (idle | active_action)).sum(),
                                                               (idle | active_action).sum())
                    if choice_count is not None:
                        values["choice_count"] = choice_count
                    minibatch_sizes.append(batch_n)
                    ratios = {key: value for key, value in values.items() if isinstance(value, MetricRatio)}
                    for key in ratios:
                        del values[key]
                    minibatch_fields.append((tuple(values), tuple(ratios)))
                    components = (component for item in ratios.values() for component in (item.numerator, item.support))
                    minibatch_metrics.append(torch.stack((*values.values(), *components)))
            if epoch == 0 and cache is not None:
                cache.flush()
            if kl_early_stopped:
                break
        self.update += 1
        self._advance_averages("update", self.update)
        if prepare_update is not None:
            prepare_update(self.ema, self.update)
        result, total_choice_n = reduce_minibatch_metrics(minibatch_sizes, minibatch_fields, minibatch_metrics)
        if self.privileged_critic is not None:
            result.update(self.train_privileged(rollout))
        if mask_unselectable:
            result.setdefault("clip_fraction", 0.0)
        result["policy_entropy"] = sum(result[f"entropy_{head}"] for head in adapter.head_names)
        if total_choice_n:
            self.anchor_kl = result["anchor_kl"]
            allow_up = not (cfg.magnet_mode not in {"none", "uniform"} and self.update <= cfg.magnet_warmup)
            early_down = kl_early_stopped and sgd_steps < 0.85 * max(1, one_epoch_steps)
            self.lr.observe(self.anchor_kl, allow_up=allow_up and not kl_early_stopped, early_stopped=early_down)
        finished_at = time.monotonic()
        sample_s = sampled_at - before
        train_s = finished_at - sampled_at
        total_s = max(1e-6, finished_at - before)
        live_env_steps = int(((~np.maximum.accumulate(rollout.done, axis=0)) | rollout.done).sum()) // 2
        extra = dict(update=self.update, lr=base_lr, lr_factor=self.lr.factor, magnet_alpha=alpha, sgd_steps=sgd_steps,
                     sgd_completion=float(sgd_steps / max(1, train.epochs * max(1, one_epoch_steps))),
                     sample_seconds=sample_s, train_seconds=train_s,
                     env_steps_per_sec=live_env_steps / total_s)
        if recurrent is not None:
            extra.update(frame_reference_seconds=frame_reference_s, frame_refresh_seconds=frame_refresh_s,
                         frame_refreshes=frame_refreshes, frame_cache_logits=recurrent.cache.storage is not None)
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
        state = dict(scope=self.scope, seed=self.seed, update=self.update, grad_steps=self.grad_steps, policy=self.policy(),
                    network=cpu_state(self.net.state_dict()),
                    critic=cpu_state(self.critic.state_dict()) if self.critic is not None else None,
                    optimizer=cpu_state(self.optimizer.state_dict()),
                    critic_optimizer=(cpu_state(self.critic_optimizer.state_dict())
                                      if self.critic_optimizer is not None else None),
                    magnet=self.magnet.state_dict(),
                    rng=self.rng.bit_generator.state, generator=self.generator.get_state(),
                    lr=self.lr.factor, anchor_kl=self.anchor_kl)
        if self.privileged_critic is not None:
            state["privileged_critic"] = dict(
                version=VALUE_CONTRACT, model=cpu_state(self.privileged_critic.state_dict()),
                optimizer=cpu_state(self.privileged_optimizer.state_dict()), steps=self.privileged_steps,
                rng=self.privileged_rng.bit_generator.state)
        return state

    def validate_state(self, payload, *, expected_update=None, expected_scope=None):
        source = verify_policy(payload["policy"], self.adapter)
        if source.training_config() != self.config.training_config():
            raise ValueError("Effective training configuration differs from checkpoint")
        update = payload["update"]
        if (type(update) is not int or update < 0 or payload["policy"]["update"] != update
                or (expected_update is not None and update != expected_update)):
            raise ValueError("Learner update differs from policy or journal")
        if expected_scope is not None and payload["scope"] != expected_scope:
            raise ValueError("Learner scope differs from journal")
        if self.privileged_critic is not None:
            private = payload.get("privileged_critic")
            if not isinstance(private, dict) or private.get("version") != VALUE_CONTRACT:
                raise ValueError("Incompatible PrivilegedCritic checkpoint")

    def restore(self, payload, *, expected_update=None, expected_scope=None):
        self.validate_state(payload, expected_update=expected_update, expected_scope=expected_scope)
        self.reset(payload["scope"], payload["seed"], None, reuse_initial=True)
        self.net.load_state_dict(payload["network"])
        self.ema.load_state_dict(payload["policy"]["model"])
        if self.critic is not None:
            self.critic.load_state_dict(payload["critic"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if self.critic_optimizer is not None:
            self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        if self.privileged_critic is not None:
            private = payload["privileged_critic"]
            self.privileged_critic.load_state_dict(private["model"])
            self.privileged_optimizer.load_state_dict(private["optimizer"])
            self.privileged_steps = private["steps"]
            self.privileged_rng.bit_generator.state = private["rng"]
        self.magnet.restore(payload["magnet"])
        self.rng.bit_generator.state = payload["rng"]
        self.generator.set_state(payload["generator"])
        self.update = payload["update"]
        self.grad_steps = payload["grad_steps"]
        self.lr.factor, self.anchor_kl = payload["lr"], payload["anchor_kl"]
