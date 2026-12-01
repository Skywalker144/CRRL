"""Shared on-policy collection, stateless epochs and recurrent BPTT."""

from collections import defaultdict
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import time
from typing import Iterator

import numpy as np
import torch
from torch.nn import functional as F

from ..config import Config
from ..games import get_adapter
from ..games.base import GameAdapter, RolloutBatch
from ..provenance import cpu_state, load
from . import magnets, regularizers, returns, surrogates
from .action_space import chain_kl
from .league import Opponent
from .schedules import KLAdaptiveLR, scale

CHECKPOINT_VERSION = 1


def device_generator(adapter, seed):
    device = adapter.device if adapter.recurrent else "cpu"
    return torch.Generator(device=device).manual_seed(seed)


def native_seed(rng):
    return int(rng.integers(0, 2 ** 31))


def take_fields(fields, index):
    return {name: value[index] for name, value in fields.items()}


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
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self._opponents = {}
        self.reset("learner", seed, None, reuse_initial=True)

    def frozen(self):
        return deepcopy(self.net).eval().requires_grad_(False)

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
        parameters = list(self.net.parameters())
        if self.critic is not None:
            parameters.extend(self.critic.parameters())
        self.optimizer = torch.optim.AdamW(parameters, lr=self.config.train.lr, eps=1e-5,
                                           weight_decay=self.config.train.weight_decay,
                                           fused=self.device.type == "cuda")
        self.scope, self.seed, self.update = scope, seed, 0
        self.rng = np.random.default_rng(seed)
        self.generator = device_generator(self.adapter, seed + 1)
        self.lr = KLAdaptiveLR(self.config.train.kl_target)
        self.anchor_kl = 0.0
        self.magnet = magnets.Magnet(self.config.selfplay, self.folder / "magnets" / scope, self.frozen)
        self._opponents.clear()
        if not self.adapter.recurrent:
            self.adapter.clear_actors({self.net})

    def policy(self, *, update=None):
        return dict(version=CHECKPOINT_VERSION, kind="splab-policy",
                    update=self.update if update is None else update, signature=self.config.signature(),
                    identity=self.adapter.identity(), config=self.config.serializable(),
                    model=cpu_state(self.ema.state_dict()))

    def play(self, left, right, pairs, seed):
        from ..evaluation import match
        return match(self.adapter, left, right, pairs=pairs, seed=seed, cache=self.folder / "match-cache")

    def roster(self, opponents):
        limit = self.config.selfplay.active_opponents
        if len(opponents) > limit:
            # IID residency draws retain the original per-game marginal over
            # the full opponent distribution even with a finite GPU roster.
            chosen = self.rng.choice(len(opponents), size=limit, p=[opp.weight for opp in opponents])
            ids, counts = np.unique(chosen, return_counts=True)
            opponents = tuple(Opponent(opponents[i].file, float(n / limit)) for i, n in zip(ids, counts))
        resident = {}
        for item in opponents:
            model = self._opponents.get(item.file)
            if model is None:
                payload = load(item.file)
                verify_policy(payload, self.adapter)
                model = self.frozen()
                model.load_state_dict(payload["model"])
            resident[item.file] = model
        self._opponents = resident
        models = (self.net, *resident.values())
        if not self.adapter.recurrent:
            self.adapter.clear_actors(set(models))
        return opponents, models

    def assign(self, games, assignment, opponents, historical_ratio=1.0):
        if len(games):
            assignment[2 * games] = assignment[2 * games + 1] = 0
        if opponents and len(games) and historical_ratio > 0:
            selected = games if historical_ratio >= 1.0 else games[self.rng.random(len(games)) < historical_ratio]
            if len(selected):
                seats = 2 * selected + self.rng.integers(0, 2, len(selected))
                assignment[seats] = 1 + self.rng.choice(len(opponents), len(selected),
                                                        p=[opp.weight for opp in opponents])

    @torch.no_grad()
    def collect(self, opponents=(), *, record=None, reference=None, alpha=0.0, historical_ratio=1.0):
        adapter, train = self.adapter, self.config.train
        games = self.config.environment.games
        rows = 2 * games
        opponents, models = self.roster(opponents)
        live = np.ones(rows, dtype=bool)
        assignment = np.zeros(rows, dtype=np.int64)
        self.assign(np.arange(games), assignment, opponents, historical_ratio)
        hidden = adapter.initial(self.net, rows, self.device)
        critic_state = adapter.initial(self.critic, rows, self.device) if self.critic is not None else None
        reference_state = adapter.initial(reference, rows, self.device) if reference is not None else None
        frames, actions, terms, probs, scores, ends, active = [], [], [], [], [], [], []
        shape_values, shape_rewards, rnad_rewards, hp_after = [], [], [], []
        completed, metrics = [], defaultdict(float)
        session = adapter.session(games, native_seed(self.rng), training=True)
        with closing(session):
            steps = adapter.max_steps if adapter.fixed_episode_batch else train.rollout_steps
            for _ in range(steps):
                frame = session.observe(training=True)
                frames.append(frame)
                active.append(live & (assignment == 0))
                step_actions = np.zeros((rows, len(adapter.head_names)), dtype=np.int64)
                logp = np.zeros_like(step_actions, dtype=np.float32)
                value = np.zeros(rows, dtype=np.float32)
                shape = np.zeros(rows, dtype=np.float32)
                for label, model in enumerate(models):
                    seats = np.flatnonzero(live & (assignment == label))
                    if not len(seats):
                        continue
                    state = hidden[:, :, seats] if hidden is not None else None
                    out = adapter.act(model, take_fields(frame.public, seats), state, self.generator)
                    step_actions[seats] = out.actions.cpu().numpy()
                    logp[seats] = out.logp.cpu().numpy()
                    value[seats] = out.value.cpu().numpy()
                    if hidden is not None:
                        hidden[:, :, seats] = out.state
                    if out.shape is not None:
                        shape[seats] = out.shape.cpu().numpy()
                if self.critic is not None:
                    private = {k: torch.as_tensor(v, device=self.device)[None] for k, v in frame.private.items()}
                    logits, critic_state = adapter.critic_value(self.critic, private, critic_state)
                    value = logits[0].sigmoid().cpu().numpy()
                if reference is not None:
                    obs = {k: torch.as_tensor(v, device=self.device) for k, v in frame.public.items()}
                    action = torch.as_tensor(step_actions, device=self.device)
                    log_ratio = torch.as_tensor(logp.sum(-1), device=self.device)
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
                terms.append(logp)
                probs.append(value)
                shape_values.append(shape)
                result = session.step(step_actions)
                ends.append(result.done.repeat(2))
                score = np.column_stack((result.score, 1 - result.score))
                scores.append((score * result.done[:, None]).reshape(-1))
                shape_rewards.append(result.reward)
                if train.auxiliary_weight and adapter.recurrent:
                    hp_after.append(session.hp)
                if result.metrics:
                    for key, item in result.metrics.items():
                        metrics[key] += float(item)
                for game in np.flatnonzero(result.done):
                    label = assignment[2 * game:2 * game + 2].max()
                    completed.append(float(result.score[game]))
                    if label and record is not None:
                        learner_seat = int(assignment[2 * game] != 0)
                        record(opponents[label - 1].file.name, float(score[game, learner_seat]))
                if adapter.fixed_episode_batch:
                    live &= ~ends[-1]
                    if not live.any():
                        break
                elif result.done.any():
                    for state in (hidden, critic_state, reference_state):
                        if state is not None:
                            state[:, :, ends[-1]] = 0
                    self.assign(np.flatnonzero(result.done), assignment, opponents, historical_ratio)
            else:
                if adapter.fixed_episode_batch:
                    raise RuntimeError("CR match did not finish within 1300 decisions")
            if adapter.fixed_episode_batch:
                probs.append(np.zeros(rows, dtype=np.float32))
                shape_values.append(np.zeros(rows, dtype=np.float32))
            else:
                last = session.observe(training=True)
                obs = {k: torch.as_tensor(v, device=self.device)[None] for k, v in last.public.items()}
                if self.critic is not None:
                    private = {k: torch.as_tensor(v, device=self.device)[None] for k, v in last.private.items()}
                    logits, _ = adapter.critic_value(self.critic, private, critic_state)
                else:
                    logits = adapter.forward(self.net, obs, hidden).value
                probs.append(logits[0].sigmoid().cpu().numpy())
                shape_values.append(np.zeros(rows, dtype=np.float32))
            active, ends = np.stack(active), np.stack(ends)
            auxiliary = {}
            if train.auxiliary_weight:
                if adapter.recurrent:
                    auxiliary = adapter.targets(ends, np.stack(hp_after))
                else:
                    auxiliary = session.target_collector.targets((~np.maximum.accumulate(ends, axis=0)) | ends)

        value = np.stack(probs)
        win_rewards = np.stack(scores)
        advantage = returns.gae(value, win_rewards, ends, train.lambda_a)
        targets = returns.lambda_returns(value, win_rewards, ends, train.lambda_v)
        advantage = returns.normalize(advantage, active)
        shape_targets = None
        if train.shape_weight:
            shapes, rewards = np.stack(shape_values), np.stack(shape_rewards)
            shape_adv = returns.gae(shapes, rewards, ends, train.lambda_a, gamma=train.shape_gamma)
            advantage += train.shape_weight * returns.normalize(shape_adv, active)
            if not adapter.recurrent:
                shape_targets = returns.lambda_returns(shapes, rewards, ends, train.lambda_v, gamma=train.shape_gamma)
        if rnad_rewards:
            zero = np.zeros_like(value)
            advantage += returns.lambda_returns(zero, np.stack(rnad_rewards), ends, train.lambda_a)
        stats = dict(episodes=len(completed), decisions=int(active.sum()))
        if completed and metrics:
            stats.update(adapter.summarize_metrics(metrics, len(completed)))
        rollout = RolloutBatch(frames, np.stack(actions), np.stack(terms), value, advantage, targets, ends, active,
                               stats, shape_targets)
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

    def rehydrate(self, model, rollout, prefix, private=False):
        if prefix is None:
            return None
        first, begin, seat = prefix
        lengths = begin - first
        hidden = self.adapter.initial(model, len(seat), self.device)
        eligible = lengths > 0
        if eligible.any():
            positions = np.arange(int(lengths.max()))[:, None]
            times = first[eligible] + np.minimum(positions, lengths[eligible] - 1)
            seats = np.broadcast_to(seat[eligible], times.shape)
            public, privileged = self.adapter.rows(rollout.frames, times, seats, self.device)
            hidden[:, :, eligible] = self.adapter.rehydrate(model, privileged if private else public,
                                                            torch.from_numpy(lengths[eligible]))
        return hidden

    def train(self, opponents=(), *, record=None, historical_ratio=1.0):
        cfg, train, adapter = self.config.selfplay, self.config.train, self.adapter
        before = time.monotonic()
        self.net.train()
        old = self.frozen()
        references = self.magnet.begin(self.net, self.update)
        alpha = self.magnet.coefficient(self.update, self.anchor_kl)
        rnad = cfg.magnet_mode == "rnad" and cfg.rnad_mode == "reward_transform"
        rollout, auxiliary = self.collect(opponents, record=record,
                                          reference=references[0] if rnad and references else None,
                                          alpha=alpha, historical_ratio=historical_ratio)
        sampled_at = time.monotonic()
        base_lr = train.lr * scale(train.lr_schedule, self.update, train.lr_decay_updates,
                                   floor=train.lr_floor, hold=train.lr_hold_updates) * self.lr.factor
        for group in self.optimizer.param_groups:
            group["lr"] = base_lr
        totals = defaultdict(lambda: [0.0, 0])
        for _ in range(train.epochs):
            for times, seats, mask, prefix in self.batches(rollout):
                index = (times, seats)
                public, private = adapter.rows(rollout.frames, times, seats, self.device)
                selected = torch.as_tensor(mask, device=self.device)

                def data(array):
                    return torch.as_tensor(array[index], device=self.device)[selected]

                with torch.no_grad():
                    hidden = self.rehydrate(self.net, rollout, prefix)
                    old_tree = adapter.forward(old, public, self.rehydrate(old, rollout, prefix)).policy.at(selected)
                    refs = () if rnad else tuple(
                        adapter.forward(m, public, self.rehydrate(m, rollout, prefix)).policy.at(selected)
                        for m in references
                    )
                    critic_hidden = (self.rehydrate(self.critic, rollout, prefix, private=True)
                                     if self.critic is not None else None)
                pred = adapter.forward(self.net, public, hidden, auxiliary=bool(train.auxiliary_weight))
                current = pred.policy.at(selected)
                actions = data(rollout.actions)
                objective = surrogates.objective(cfg, current, actions, data(rollout.logp), data(rollout.advantage))
                value_loss = F.binary_cross_entropy_with_logits(pred.value[selected], data(rollout.targets))
                if self.critic is not None:
                    privileged, _ = adapter.critic_value(self.critic, private, critic_hidden)
                    value_loss = value_loss + F.binary_cross_entropy_with_logits(privileged[selected], data(rollout.targets))
                if rollout.shape_targets is not None:
                    value_loss = value_loss + F.smooth_l1_loss(pred.shape[selected], data(rollout.shape_targets))
                magnet_loss = magnets.loss(cfg, current, refs, alpha)
                entropy, shares = current.entropy(detach_weights=cfg.exploration == "entropy_barrier")
                loss = objective.loss.mean() + train.value_weight * value_loss + magnet_loss
                if cfg.exploration == "entropy_floor":
                    loss = loss + regularizers.entropy_floor(entropy, cfg.exploration_alpha)
                elif cfg.exploration == "entropy_barrier":
                    loss = loss + regularizers.entropy_barrier(entropy, shares, self.config.entropy_minima(), cfg.exploration_alpha)
                if train.auxiliary_weight:
                    loss = loss + train.auxiliary_weight * adapter.auxiliary(pred, private, auxiliary, index, selected)
                if cfg.prior_mode == "game_default" and hasattr(adapter, "prior"):
                    loss = loss + adapter.prior(self.net, current, old_tree)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]["params"], train.grad_clip,
                                                      error_if_nonfinite=True)
                self.optimizer.step()
                self.magnet.advance(self.net, "step")
                with torch.no_grad():
                    for ema, parameter in zip(self.ema.parameters(), self.net.parameters(), strict=True):
                        ema.lerp_(parameter, 1 - train.policy_ema)
                    idle = adapter.idle(actions)
                    values = dict(loss=loss, policy_loss=objective.loss.mean(), value_bce=value_loss,
                                  magnet_loss=magnet_loss, anchor_kl=sum(chain_kl(current, old_tree)).mean(),
                                  clip_fraction=objective.clipped.float().mean(), grad_norm=grad)
                    values.update({f"entropy_{head}": ent.mean() for head, ent in zip(adapter.head_names, entropy)})
                    names = (*values, "clip_idle", "clip_active")
                    batch_metrics = torch.stack((*values.values(), (objective.clipped & idle).sum(),
                                                 (objective.clipped & ~idle).sum(), idle.sum())).cpu().tolist()
                    count = int(mask.sum())
                    idle_count = int(batch_metrics[-1])
                    weights = [count] * len(values) + [idle_count, count - idle_count]
                    for i, (name, weight) in enumerate(zip(names, weights)):
                        if weight:
                            totals[name][0] += batch_metrics[i] * (weight if i < len(values) else 1)
                            totals[name][1] += weight
        self.update += 1
        self.magnet.advance(self.net, "update")
        result = {key: value / weight for key, (value, weight) in totals.items()}
        self.anchor_kl = result["anchor_kl"]
        self.lr.observe(self.anchor_kl)
        return dict(result, **rollout.stats, update=self.update, lr=base_lr, magnet_alpha=alpha,
                    sample_seconds=sampled_at - before, train_seconds=time.monotonic() - sampled_at)

    def state(self):
        return dict(scope=self.scope, seed=self.seed, update=self.update, policy=self.policy(),
                    network=cpu_state(self.net.state_dict()),
                    critic=cpu_state(self.critic.state_dict()) if self.critic is not None else None,
                    optimizer=cpu_state(self.optimizer.state_dict()), magnet=self.magnet.state_dict(),
                    rng=self.rng.bit_generator.state, generator=self.generator.get_state(),
                    lr=self.lr.factor, anchor_kl=self.anchor_kl)

    def restore(self, payload):
        verify_policy(payload["policy"], self.adapter)
        self.reset(payload["scope"], payload["seed"], payload["policy"], reuse_initial=True)
        self.net.load_state_dict(payload["network"])
        if self.critic is not None:
            self.critic.load_state_dict(payload["critic"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.magnet.restore(payload["magnet"])
        self.rng.bit_generator.state = payload["rng"]
        self.generator.set_state(payload["generator"])
        self.update = payload["update"]
        self.lr.factor, self.anchor_kl = payload["lr"], payload["anchor_kl"]
