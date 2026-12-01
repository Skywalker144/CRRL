"""LoL 1v1 v6 observations, recurrent policy and native batch session."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from ...config import Config
from ..base import Observation, PolicyOutput, Prediction, Transition
from .arena import ACTION_FIELDS, ENCODER_FIELDS, FIELDS, METRICS, Batch, Cmd, entity_limit, load_champion, trim_entities
from .bots import BOTS, actions
from .policy import Policy, PrivilegedCritic, logs, sample_terms, tensor_obs
from .tactics import summarize as summarize_tactics


class ArenaSession:
    def __init__(self, adapter, games, seed, training):
        self.adapter = adapter
        self.native = Batch(adapter.spec, games, seed, adapter.config.environment.threads, mirror=training)
        self.games = games
        self.seeds = [(seed + 0x61C8864680B583EB * i) % (1 << 64) for i in range(games)]
        self.turn = 0
        self.capture_aux = training and adapter.config.train.auxiliary_weight > 0
        self._next = None

    def fields(self, observation, keys):
        return {k: np.ascontiguousarray(v).reshape(self.games * 2, *v.shape[2:])
                for k, v in trim_entities(observation, self.adapter.entities).items() if k in keys}

    def observe(self, *, training=False):
        native = self.native.observe() if self._next is None else self._next
        self._next = None
        public = self.fields(native, (*ENCODER_FIELDS, *ACTION_FIELDS))
        private = {}
        if training and (self.adapter.config.network.privileged_critic or self.adapter.config.train.auxiliary_weight):
            private = self.fields(self.native.observe_privileged(),
                                  (*ENCODER_FIELDS, "privileged_feat", "belief_target", "belief_cast"))
        return Observation(public, private)

    def step(self, orders):
        done, score, stats = self.native.advance(orders.astype(np.int32).reshape(self.games, 2, 3))
        self.turn += 1
        if self.capture_aux:
            self._next = self.native.observe()
            post = self._next["fighter_feat"][:, :, 0, FIELDS["fighter_feat"]["hp"]]
            hp = post[:, 0] - post[:, 1]
            hp[done] = stats[done, METRICS.index("hp_diff")]
            self.hp = np.column_stack((hp, -hp)).reshape(-1)
        metrics = {key: total for key, total in zip(METRICS, stats[done].sum(axis=0))} if done.any() else None
        return Transition(done, score, np.zeros(self.games * 2, dtype=np.float32), metrics)

    def bot(self, name, obs, seats):
        return actions(name, obs, np.asarray(self.seeds, dtype=np.uint64)[seats // 2], self.turn,
                       self.adapter.radius)

    def close(self):
        self.native = None


class Adapter:
    recurrent = True
    fixed_episode_batch = False
    head_names = ("cmd", "dir", "dist")
    bots = BOTS

    def __init__(self, config: Config, device):
        self.config, self.device = config, torch.device(device)
        options = {} if config.environment.limit is None else {"limit": config.environment.limit}
        specs = [load_champion(name, **options) for name in config.environment.champions]
        self.spec = specs[0] if len(specs) == 1 else specs
        self.entities = entity_limit(self.spec)
        self.radius = specs[0]["arena"]["radius"]
        arena = specs[0]["arena"]
        self.max_steps = math.ceil(arena["limit"] * arena["hz"] / arena["decision_ticks"]) + 2

    summarize_metrics = staticmethod(summarize_tactics)

    def identity(self):
        return {"game": "lol", "spec": self.spec}

    def model(self):
        n = self.config.network
        bias = 1.1 if self.config.selfplay.prior_mode == "game_default" else 0.0
        return Policy(n.width, n.layers, n.auxiliary, bias, n.entity_dim)

    def critic(self):
        n = self.config.network
        return PrivilegedCritic(n.width, n.layers, n.entity_dim) if n.privileged_critic else None

    def session(self, games, seed, *, training=False):
        return ArenaSession(self, games, seed, training)

    def amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16,
                              enabled=self.device.type == "cuda" and self.config.train.bf16)

    def initial(self, model, rows, device):
        return model.initial(rows, device)

    def act(self, model, obs, state, generator, temperature=1.0):
        public = {k: v[None] for k, v in tensor_obs(obs, self.device).items()}
        with self.amp():
            action, raw, value, state = model.act(public, state, generator, temperature)
        logp = sample_terms(logs(raw, public["legal_cmd"]), action, public)
        return PolicyOutput(action[0], logp[0], value[0].sigmoid(), state)

    def forward(self, model, obs, state, *, auxiliary=False):
        with self.amp():
            trunk, value, aux, state = model(obs, state, auxiliary=auxiliary)
            policy = model.distribution(trunk, obs)
        return Prediction(policy, value, state, aux or ())

    def critic_value(self, model, obs, state):
        with self.amp():
            return model(obs, state)

    def rehydrate(self, model, obs, lengths):
        with self.amp():
            return model.rehydrate(obs, lengths)

    def rows(self, frames, times, seats, device):
        def collect(key):
            source = [getattr(frame, key) for frame in frames]
            result = {}
            for field in source[0]:
                storage = np.empty((*times.shape, *source[0][field].shape[1:]), dtype=source[0][field].dtype)
                for t in np.unique(times):
                    where = times == t
                    storage[where] = source[t][field][seats[where]]
                result[field] = torch.as_tensor(storage, device=device)
            return result

        return collect("public"), collect("private")

    @staticmethod
    def idle(actions):
        return actions[..., 0] <= int(Cmd.MOVE)

    def auxiliary(self, pred, private, targets, index, mask):
        hp, position, velocity, cast = pred.aux
        target = private["belief_target"][mask]
        p = F.smooth_l1_loss(position[mask], target[..., :2])
        v = F.smooth_l1_loss(velocity[mask], target[..., 2:])
        label = private["belief_cast"].reshape_as(mask)[mask].long()
        belief = p + v + F.cross_entropy(cast[mask], label)
        hp_target, valid = (torch.as_tensor(v[index], device=self.device)[mask]
                            for v in (targets["hp"], targets["hp_valid"]))
        hp_loss = (hp[mask] - hp_target).square()
        return belief + 0.5 * (hp_loss[:, 0].mean() + (hp_loss[:, 1] * valid).sum() / valid.sum().clamp_min(1))

    def targets(self, done, hp_after):
        t = np.arange(len(done))[:, None]
        end = np.minimum.accumulate(np.where(done, t, len(done))[::-1], axis=0)[::-1]
        final = np.minimum(end, len(done) - 1)
        short = np.take_along_axis(hp_after, np.minimum(t + 12, final), 0)
        last = np.take_along_axis(hp_after, final, 0)
        return {"hp": np.stack((short, last), -1), "hp_valid": end < len(done)}
