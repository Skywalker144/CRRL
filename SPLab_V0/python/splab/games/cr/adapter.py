"""CR M1 observations, stateless BattleNet and graph-backed inference."""

import numpy as np
import torch
from torch.nn import functional as F

from ...config import Config
from ...core.action_space import ActionTree, Head, categorical_kl, weighted
from ..base import PolicyOutput, Prediction
from .actor import Actor, sample_heads
from .arena import OBS_VERSION
from .battle import BattleNet
from .catalog import CLASSIC6, CLASSIC_DECKS, FIELDS, Catalog, pool_names
from .parallel import ArenaSession
from .runtime import prepare_runtime
from .targets import auxiliary


def tensors(obs, device):
    return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}


def arena_identity(arena):
    return {"game": "cr", "obs": OBS_VERSION, "data": arena.v.data_version,
            "vocabulary": arena.v.vocabulary_hash, "content_sha": arena.v.content_sha,
            "mask_version": arena.v.metadata["mask_version"], "pool": arena.catalog.signature,
            "pool_names": list(arena.catalog.names)}


def make_model(config, vocab, scalars):
    n = config.network
    return BattleNet(vocab, scalars, n.width, n.layers, n.heads, len(FIELDS),
                     game_prior=config.selfplay.prior_mode == "game_default", auxiliary=n.auxiliary)


class Adapter:
    recurrent = False
    fixed_episode_batch = True
    max_steps = 1300
    head_names = ("cmd", "pos")

    def __init__(self, config: Config, device):
        prepare_runtime()
        self.config, self.device = config, torch.device(device)
        deck = config.environment.deck
        self.deck = CLASSIC_DECKS.get(deck)
        if deck == "classic6":
            names = sorted({card for name in CLASSIC6 for card in CLASSIC_DECKS[name]})
        elif deck == "random":
            names = pool_names(config.environment.pool)
        else:
            names = self.deck
        self.catalog = Catalog(names=names)
        self.bots = ("ScriptedBot", "PekkaBot") if deck == "pekka-bridge" else ("ScriptedBot",)
        self._blueprint = None
        self._actors = {}

    def blueprint(self):
        if self._blueprint is None:
            session = self.session(1, self.config.run.seed)
            try:
                rows = session.observe().public
                names = ("", *session.arena.v.vocabulary)
                self._identity = arena_identity(session.arena)
                self._blueprint = (
                    len(names) - 1, rows["scalars"].shape[-1],
                    torch.from_numpy(self.catalog.matrix(names)),
                    torch.from_numpy(self.catalog.matrix(names, entity=True, public_effects=True)),
                )
            finally:
                session.close()
        return self._blueprint

    def identity(self):
        self.blueprint()
        return self._identity

    def model(self):
        vocab, scalars, card_static, entity_static = self.blueprint()
        model = make_model(self.config, vocab, scalars)
        model.card_static.copy_(card_static)
        model.entity_static.copy_(entity_static)
        return model

    @staticmethod
    def critic():
        return None

    def session(self, games, seed, *, training=False):
        return ArenaSession(self, games, seed, training)

    @staticmethod
    def initial(model, rows, device):
        return None

    def drop_actors(self, models):
        for model in models:
            self._actors.pop(model, None)

    def clear_actors(self, keep):
        self._actors = {m: a for m, a in self._actors.items() if m in keep}

    @staticmethod
    def distribution(cmd, pos, mask):
        legal = F.pad(mask.any(-1), (1, 0), value=True)
        return ActionTree.from_logits(cmd, legal,
                                      Head(F.pad(pos, (0, 0, 1, 0)), F.pad(mask.any(-1), (1, 0)),
                                           F.pad(mask, (0, 0, 1, 0))))

    def act(self, model, obs, state, generator, temperature=1.0):
        if self.config.train.cuda_graph and self.device.type == "cuda" and temperature == 1.0:
            actor = self._actors.get(model)
            if actor is None:
                actor = self._actors[model] = Actor(model, self.device, bf16=self.config.train.bf16)
            rows = len(obs["ent"])
            bucket = max(8, 1 << (rows - 1).bit_length())
            uniform = np.zeros((bucket, 2), dtype=np.float32)
            uniform[:rows] = torch.rand((rows, 2), generator=generator, device="cpu").numpy()
            if rows != bucket:
                indices = np.minimum(np.arange(bucket), rows - 1)
                obs = {name: array[indices] for name, array in obs.items()}
            action, logp, value, shape = (x[:rows] for x in actor(obs, uniform))
            return PolicyOutput(action, logp, value, shape=shape)
        pred = self.forward(model, tensors(obs, self.device), None)
        cmd = pred.policy.cmd
        pos = pred.policy.heads[0].logits[..., 1:, :]
        if temperature <= torch.finfo(cmd.dtype).tiny:
            actions = pred.policy.sample(temperature=0)
        else:
            uniforms = torch.rand((len(cmd), 2), generator=generator, device="cpu").to(cmd.device)
            cmd = ((cmd - cmd.amax(-1, keepdim=True)) / temperature).log_softmax(-1)
            pos = ((pos - pos.amax(-1, keepdim=True)) / temperature).log_softmax(-1)
            c, g = sample_heads(cmd, pos, uniforms)
            actions = torch.stack((c, g.masked_fill(c == 0, 0)), -1)
        return PolicyOutput(actions, pred.policy.selected(actions)[0], pred.value.sigmoid(), shape=pred.shape)

    def forward(self, model, obs, state, *, auxiliary=False):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            cmd, pos, value, mask, *extra = model(obs, with_aux=auxiliary, with_shape=True)
        return Prediction(self.distribution(cmd, pos, mask), value, aux=extra[0] if len(extra) == 2 else (),
                          shape=extra[-1])

    def rows(self, frames, times, seats, device):
        unique = np.unique(times)
        bucket = max(frames[t].public["events"].shape[2] for t in unique)
        first = frames[0].public
        result = {}
        for key, data in first.items():
            dimensions = (data.shape[1], bucket, data.shape[3]) if key == "events" else data.shape[1:]
            output = np.zeros((*times.shape, *dimensions), dtype=data.dtype)
            for t in unique:
                where = times == t
                values = frames[t].public[key][seats[where]]
                if key == "events":
                    output[where, :, :values.shape[2], :] = values
                else:
                    output[where] = values
            result[key] = torch.as_tensor(output, device=device)
        return result, {}

    @staticmethod
    def idle(actions):
        return actions[..., 0] == 0

    def auxiliary(self, pred, private, targets, index, mask):
        return auxiliary(pred, targets, index, mask, self.device)

    def prior(self, model, tree, old):
        if self.config.selfplay.prior_mode == "none":
            return tree.cmd.new_zeros(())
        legal = tree.legal[..., 1:]
        count = legal.sum(-1, keepdim=True)
        has_card = count.squeeze(-1) > 0
        multi = count.squeeze(-1) >= 2
        wait = torch.where(count > 0, model.wait_reference, 1.0)
        ref = torch.cat((wait, legal * ((1 - wait) / count.clamp_min(1))), -1)
        reference = ref.masked_fill(ref == 0, 1).log().masked_fill(ref == 0, -torch.inf)
        wait_kl = (categorical_kl(tree.cmd, reference) * has_card).sum() / has_card.sum().clamp_min(1)
        size = tree.heads[0].legal[..., 1:, :].sum(-1)
        uniform = tree.uniforms()
        position_kl = categorical_kl(tree.heads[0].logits[..., 1:, :], uniform.heads[0].logits[..., 1:, :])
        normalized = position_kl / size.clamp_min(2).float().log()
        position_kl = (weighted(old.cmd[..., 1:].exp(), normalized).sum(-1) * has_card).sum() / has_card.sum().clamp_min(1)
        slot = tree.cmd[..., 1:]
        safe_slot = slot.masked_fill(count == 0, 0)
        cond = (safe_slot - safe_slot.logsumexp(-1, keepdim=True)).masked_fill(~legal, -torch.inf)
        uniform_slot = (-count.clamp_min(1).float().log()).expand_as(cond).masked_fill(~legal, -torch.inf)
        slot_kl = (categorical_kl(uniform_slot, cond) * multi).sum() / multi.sum().clamp_min(1)
        return 0.02 * wait_kl + 0.005 * slot_kl + 0.005 * position_kl
