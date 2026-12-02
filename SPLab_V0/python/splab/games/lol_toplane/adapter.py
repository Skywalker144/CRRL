"""SPLab's interleaved, two-seat session and stateless policy contract."""

import math

import numpy as np
import torch

from ...core.action_space import ActionTree, Head, row
from ..base import Observation, PolicyOutput, Prediction, Transition
from . import Batch, Cmd, DT
from . import bots
from .net import Policy, PrivilegedCritic


class Session:
    def __init__(self, adapter, games, seed, training):
        self.native = Batch(games=games, seed=seed, threads=adapter.threads, **adapter.rules)
        self.games = games
        self.training = training
        self.private = adapter.use_value or adapter.use_q

    def observe(self, *, training=False):
        return Observation(self.native.obs(), self.native.priv_obs() if self.training and training and self.private else {})

    def step(self, actions):
        done, score = self.native.batch_step(actions)
        if self.training and done.any():
            self.native.reset_done()
        return Transition(done, score, np.zeros(self.games * 2, dtype=np.float32))

    def bot(self, name, obs, seats):
        if name != "LaneBot":
            raise ValueError(f"Unknown top-lane bot {name!r}")
        return bots.actions(obs)

    def close(self):
        self.native = None


def _sample(tree, generator, greedy):
    if greedy:
        return tree.sample(temperature=0)

    def draw(logs):
        noise = torch.empty(logs.shape, dtype=logs.dtype, device=generator.device)
        noise.exponential_(generator=generator)
        return (logs - noise.to(logs.device).log()).argmax(-1)

    choices = [draw(tree.cmd)]
    for head in tree.heads:
        logits = row(head.logits, choices[0])
        if head.parent is not None:
            logits = row(logits, choices[head.parent + 1])
        choices.append(draw(logits))
    return torch.stack(choices, -1)


def _tensors(fields, device):
    return {k: torch.as_tensor(v, device=device) for k, v in fields.items()}


class Adapter:
    recurrent = False
    fixed_episode_batch = False
    head_names = ("cmd", "dir", "dist", "shop")
    bots = ("LaneBot",)

    def __init__(self, config=None, device="cpu", *, max_time=None, start_level=None, enable_shop=None, threads=None):
        self.config = config
        self.device = torch.device(device)
        env = config.environment if config else None
        limit = env.limit if max_time is None and env else max_time
        if start_level is None:
            start_level = getattr(env, "start_level", 1)
        if enable_shop is None:
            enable_shop = getattr(env, "enable_shop", True)
        self.rules = dict(max_time=900.0 if limit is None else limit, start_level=start_level, enable_shop=enable_shop)
        self.threads = threads if threads is not None else env.threads if env else 1
        self.max_steps = math.ceil(self.rules["max_time"] / DT)
        self.use_value = config is None or config.network.privileged_critic
        self.use_q = config is None or bool(config.selfplay.cf_regret_weight)
        self.bf16 = bool(config and config.train.bf16)
        if config and (config.train.auxiliary_weight or config.train.shape_weight):
            raise ValueError("Top lane supports terminal W/D/L training with auxiliary_weight=shape_weight=0")

    def identity(self):
        return {"game": "lol_toplane", "rules_version": 1, **self.rules}

    def _network(self):
        if self.config is None:
            return {}
        n = self.config.network
        return dict(width=n.width, layers=n.layers, heads=n.heads)

    def model(self):
        return Policy(**self._network())

    def critic(self):
        if self.use_value or self.use_q:
            return PrivilegedCritic(**self._network(), command_values=self.use_q)
        return None

    def session(self, games, seed, *, training=False):
        return Session(self, games, seed, training)

    @staticmethod
    def initial(model, rows, device):
        return None

    def forward(self, model, obs, state=None, *, auxiliary=False, with_command_features=False):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16 and self.device.type == "cuda"):
            tree, value = model(obs)
        return Prediction(tree, value.float())

    def act(self, model, obs, state, generator, temperature=1.0):
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        pred = self.forward(model, _tensors(obs, self.device), state)
        tree = pred.policy
        greedy = temperature <= torch.finfo(tree.cmd.dtype).tiny
        if not greedy and temperature != 1:
            def scale(logs):
                return (logs - logs.amax(-1, keepdim=True)) / temperature
            behavior = ActionTree.from_logits(scale(tree.cmd), tree.legal, *(
                Head(scale(h.logits), h.active, h.legal, h.parent) for h in tree.heads
            ))
        else:
            behavior = tree
        action = _sample(behavior, generator, greedy)
        terms = tree.selected(action)[0]
        actual = None
        if greedy:
            actual = torch.zeros_like(terms)
        elif temperature != 1:
            actual = behavior.selected(action)[0]
        return PolicyOutput(action, terms, pred.value.sigmoid(), behavior_logp=actual)

    def _critic(self, model, private):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16 and self.device.type == "cuda"):
            value, q = model(private)
        return value.float(), None if q is None else q.float()

    def critic_value(self, model, private, state):
        return self._critic(model, private)[0], None

    def training_critic(self, model, private, state, pred):
        value, command_values = self._critic(model, private)
        return value if self.use_value else None, command_values

    @staticmethod
    def rows(frames, times, seats, device):
        # Frames at different wave numbers can have different padding widths.
        def gather(attribute):
            source = [getattr(frame, attribute) for frame in frames]
            result = {}
            steps = np.unique(times)
            for key, example in source[steps[0]].items():
                tail = example.shape[1:]
                if key in ("entities", "entity_mask"):
                    tail = (max(source[t][key].shape[1] for t in steps), *tail[1:])
                out = np.zeros((*times.shape, *tail), dtype=example.dtype)
                for t in steps:
                    take = times == t
                    part = source[t][key][seats[take]]
                    if key in ("entities", "entity_mask"):
                        out[take, :part.shape[1]] = part
                    else:
                        out[take] = part
                result[key] = torch.as_tensor(out, device=device)
            return result
        return gather("public"), gather("private")

    @staticmethod
    def idle(actions):
        return actions[..., 0] == Cmd.WAIT

    # Trainer/evaluator lifecycle hooks for stateless inference; this adapter owns no graph cache.
    @staticmethod
    def clear_actors(keep):
        pass

    @staticmethod
    def drop_actors(models):
        pass
