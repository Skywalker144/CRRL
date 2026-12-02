"""CR M1 observations, stateless BattleNet and graph-backed inference."""

import numpy as np
import torch
from torch.nn import functional as F

from ...config import Config
from ...core.action_space import ActionTree, Head, categorical_kl, chosen, logsumexp, row, weighted
from ...core.schedules import scale
from ..base import PolicyOutput, Prediction, frame_rows
from .actor import Actor, sample_heads
from .arena import ENTITY, OBS_VERSION
from .battle import BattleNet, CommandCritic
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

    def critic(self):
        if self.config.selfplay.cf_regret_weight:
            return CommandCritic(self.blueprint()[0], self.config.network.width)
        return None

    def training_critic(self, model, private, state, pred):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            return None, model(pred.command_features, private)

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
        behavior = None
        if temperature <= torch.finfo(cmd.dtype).tiny:
            actions = pred.policy.sample(temperature=0)
            behavior = torch.zeros_like(actions, dtype=cmd.dtype)
        else:
            uniforms = torch.rand((len(cmd), 2), generator=generator, device="cpu").to(cmd.device)
            cmd = ((cmd - cmd.amax(-1, keepdim=True)) / temperature).log_softmax(-1)
            pos = ((pos - pos.amax(-1, keepdim=True)) / temperature).log_softmax(-1)
            c, g = sample_heads(cmd, pos, uniforms)
            actions = torch.stack((c, g.masked_fill(c == 0, 0)), -1)
            if temperature != 1:
                behavior = torch.stack((chosen(cmd, c), chosen(row(pos, (c - 1).clamp_min(0)), g)
                                        .masked_fill(c == 0, 0)), -1)
        return PolicyOutput(actions, pred.policy.selected(actions)[0], pred.value.sigmoid(), shape=pred.shape,
                            behavior_logp=behavior)

    def forward(self, model, obs, state, *, auxiliary=False, with_command_features=False):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            cmd, pos, value, mask, *extra = model(obs, with_aux=auxiliary, with_shape=True,
                                                 with_command_features=with_command_features)
        features = extra.pop() if with_command_features else None
        return Prediction(self.distribution(cmd, pos, mask), value, aux=extra[0] if len(extra) == 2 else (),
                          shape=extra[-1], command_features=features)

    @staticmethod
    def rows(frames, times, seats, device):
        return frame_rows(frames, times, seats, device, padded=("events", 2))

    @staticmethod
    def idle(actions):
        return actions[..., 0] == 0

    def rollout_metrics(self, rollout):
        active = rollout.active
        if not active.any():
            return {}
        if not hasattr(self, "_card_family"):
            static = self.blueprint()[2].numpy()[:, 1:4]
            self._card_family = np.where(static.sum(-1) > 0, static.argmax(-1), -1)
        family_table = self._card_family
        actions = rollout.actions
        steps = len(rollout.frames)
        opp_total = wait_on_opp = active_total = elx8_total = cap_total = 0
        family_hist = np.zeros((3, 576), dtype=np.int64)
        spell_casts = spell_near = 0
        kind_i, side_i, x_i, y_i, flags_i = (ENTITY.index(k) for k in ("kind", "side", "x", "y", "flags"))
        for t in range(steps):
            act_row = active[t]
            if not act_row.any():
                continue
            pub = rollout.frames[t].public
            cmd = actions[t, act_row, 0]
            pos = actions[t, act_row, 1]
            active_total += len(cmd)
            scalars = pub["scalars"][act_row]
            avail = (scalars[:, 1].astype(np.float32) - scalars[:, 2].astype(np.float32)) * 10.0
            elx8_total += int((avail >= 8.0).sum())
            cap_total += int((avail >= 9.99).sum())
            has_card = pub["mask"][act_row].any(axis=-1)
            opp_total += int(has_card.sum())
            wait_on_opp += int((has_card & (cmd == 0)).sum())
            played = cmd > 0
            if not played.any():
                continue
            play_cmd = cmd[played] - 1
            play_pos = pos[played]
            hand = pub["cards"][act_row][played, :4]
            card_ids = hand[np.arange(len(play_cmd)), play_cmd]
            fams = family_table[card_ids]
            valid = fams >= 0
            if valid.any():
                np.add.at(family_hist, (fams[valid], play_pos[valid]), 1)
            spells = fams == 2
            if spells.any():
                spell_casts += int(spells.sum())
                cells = play_pos[spells]
                sx = (cells % 18) * 1000 + 500
                sy = (cells // 18) * 1000 + 500
                ent = pub["ent"][act_row][played][spells]
                enemy = (ent[:, :, kind_i] == 1) & (ent[:, :, side_i] == 1) & ((ent[:, :, flags_i] & 33) == 1)
                dx = ent[:, :, x_i].astype(np.float32) - sx[:, None]
                dy = ent[:, :, y_i].astype(np.float32) - sy[:, None]
                spell_near += int((enemy & (dx * dx + dy * dy <= 2500.0 ** 2)).any(axis=1).sum())
        out = {}
        if active_total:
            out["elixir8_fraction"] = float(elx8_total / active_total)
            out["at_cap"] = float(cap_total / active_total)
        if opp_total:
            out["active_wait"] = float(wait_on_opp / opp_total)
        total_plays = int(family_hist.sum())
        if total_plays:
            names = ("troop", "building", "spell")

            def spatial(counts, prefix):
                n = int(counts.sum())
                if not n:
                    return
                grid = counts.reshape(32, 18)
                ordered = np.sort(counts)
                out[f"{prefix}_top1_share"] = float(ordered[-1] / n)
                out[f"{prefix}_top5_share"] = float(ordered[-5:].sum() / n)
                out[f"{prefix}_left_share"] = float(grid[:, :9].sum() / n)

            spatial(family_hist.sum(axis=0), "play_all")
            for idx, name in enumerate(names):
                n = int(family_hist[idx].sum())
                out[f"family_{name}_share"] = float(n / total_plays)
                spatial(family_hist[idx], f"play_{name}")
        if spell_casts:
            out["spell_near_enemy_rate"] = float(spell_near / spell_casts)
        return out

    def auxiliary(self, pred, private, targets, index, mask):
        return auxiliary(pred, targets, index, mask, self.device)

    def prepare_update(self, model, ema, update: int) -> None:
        cfg = self.config.selfplay
        if cfg.prior_mode == "game_default" and cfg.prior_decay_updates > 0:
            floor = 0.020 * scale("cosine", update, cfg.prior_decay_updates)
            model.slot_floor.fill_(floor)
            ema.slot_floor.fill_(floor)

    def prior(self, model, tree, old, *, update: int = 0):
        cfg = self.config.selfplay
        if cfg.prior_mode == "none":
            return tree.cmd.new_zeros(())
        horizon = cfg.prior_decay_updates
        if horizon:
            decay = scale("cosine", update, horizon)
            cmd_alpha, slot_alpha = 0.015 * decay, 0.025 * decay
            pos_alpha = 0.010 * scale("cosine", update, max(1, round(horizon * 0.625)))
            if cmd_alpha == slot_alpha == pos_alpha == 0:
                return tree.cmd.new_zeros(())
        else:
            cmd_alpha, slot_alpha, pos_alpha = 0.02, 0.005, 0.005

        legal = tree.legal[..., 1:]
        count = legal.sum(-1, keepdim=True)
        has_card = count.squeeze(-1) > 0
        multi = count.squeeze(-1) >= 2
        slot = tree.cmd[..., 1:]
        if horizon:
            timing = torch.stack((tree.cmd[..., 0], logsumexp(slot, -1)), -1)
            reference = tree.cmd.new_tensor((model.wait_reference, 1 - model.wait_reference)).log()
        else:
            timing = tree.cmd
            wait = torch.where(count > 0, model.wait_reference, 1.0)
            ref = torch.cat((wait, legal * ((1 - wait) / count.clamp_min(1))), -1)
            reference = ref.masked_fill(ref == 0, 1).log().masked_fill(ref == 0, -torch.inf)
        timing_kl = (categorical_kl(timing, reference) * has_card).sum() / has_card.sum().clamp_min(1)
        size = tree.heads[0].legal[..., 1:, :].sum(-1)
        uniform = tree.uniforms()
        position_kl = categorical_kl(tree.heads[0].logits[..., 1:, :], uniform.heads[0].logits[..., 1:, :])
        normalized = position_kl / size.clamp_min(2).float().log()
        old_slot = old.cmd[..., 1:]
        if horizon:
            normalized = normalized.masked_fill(size <= 1, 0)
            old_slot = old_slot.detach()
        position_kl = (weighted(old_slot.exp(), normalized).sum(-1) * has_card).sum() / has_card.sum().clamp_min(1)
        safe_slot = slot.masked_fill(count == 0, 0)
        cond = (safe_slot - safe_slot.logsumexp(-1, keepdim=True)).masked_fill(~legal, -torch.inf)
        uniform_slot = (-count.clamp_min(1).float().log()).expand_as(cond).masked_fill(~legal, -torch.inf)
        slot_kl = (categorical_kl(uniform_slot, cond) * multi).sum() / multi.sum().clamp_min(1)
        return cmd_alpha * timing_kl + slot_alpha * slot_kl + pos_alpha * position_kl
