"""CR M1 observations, stateless BattleNet and graph-backed inference."""

import numpy as np
import torch
from torch.nn import functional as F

from ...config import CR_SLOT_KL_INITIAL, Config
from ...core.action_space import (ActionTree, Head, categorical_entropy, categorical_kl, chosen,
                                  logsumexp, row, weighted)
from ...core.schedules import scale
from ..base import PolicyOutput, Prediction, frame_rows, to_device
from .actor import Actor, sample_heads
from .arena import DECISION_SECONDS, ENTITY, OBS_VERSION
from .battle import BattleNet, CommandCritic
from .catalog import CLASSIC6, CLASSIC_DECKS, FIELDS, Catalog, pool_names
from .parallel import ArenaSession
from .runtime import prepare_runtime
from .targets import auxiliary

CARD_FAMILIES = ("troop", "building", "spell")


def tensors(obs, device):
    return {k: to_device(v, device) for k, v in obs.items()}


def compact_entities(entities):
    # Only a common suffix of invalid IDs is dispensable. Live rows beyond
    # the attention limit still contribute to the spatial grid.
    used = np.flatnonzero((entities[..., 0] > 0).any(axis=0))
    width = (int(used[-1]) // 8 + 1) * 8 if len(used) else 8
    return np.ascontiguousarray(entities[:, :width])


def arena_identity(arena):
    return {"game": "cr", "obs": OBS_VERSION, "data": arena.v.data_version,
            "vocabulary": arena.v.vocabulary_hash, "content_sha": arena.v.content_sha,
            "mask_version": arena.v.metadata["mask_version"], "pool": arena.catalog.signature,
            "pool_names": list(arena.catalog.names)}


def make_model(config, vocab, scalars):
    n = config.network
    cls = BattleNet
    if n.arch != "battlenet":
        from .architectures import ARCHITECTURES
        cls = ARCHITECTURES[n.arch]
    return cls(vocab, scalars, n.width, n.layers, n.heads, len(FIELDS),
                     game_prior=config.selfplay.prior_mode == "game_default", auxiliary=n.auxiliary,
                     wait_reference=0.94 if config.selfplay.prior_decay_updates else 0.93)


class Adapter:
    recurrent = False
    fixed_episode_batch = True
    mask_unselectable = True
    shape_event_lambdas = (0.995, 0.92)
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
        self._use_graphs = True

    def blueprint(self):
        if self._blueprint is None:
            session = self.session(1, self.config.run.seed)
            try:
                rows = session.observe().public
                arena = session.arena
                names = ("", *arena.v.vocabulary)
                self._card_ids = {name: idx for idx, name in enumerate(names) if name}
                self._card_names = names
                self._entity_kinds = arena.s.kinds
                self._entity_flags = arena.s.flags
                self._tile_units = arena.s.tile_units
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

    def session(self, games, seed, *, training=False, shaping=None):
        return ArenaSession(self, games, seed, training, shaping=shaping)

    def training_session(self, games, seed, *, shaping):
        return self.session(games, seed, training=True, shaping=shaping)

    @staticmethod
    def initial(model, rows, device):
        return None

    def drop_actors(self, models):
        dropped = [model for model in models if model in self._actors]
        if dropped and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        for model in dropped:
            self._actors.pop(model, None)

    def clear_actors(self, keep):
        self.drop_actors(model for model in self._actors if model not in keep)

    @staticmethod
    def distribution(cmd, pos, mask):
        legal = F.pad(mask.any(-1), (1, 0), value=True)
        return ActionTree.from_logits(cmd, legal,
                                      Head(F.pad(pos, (0, 0, 1, 0)), F.pad(mask.any(-1), (1, 0)),
                                           F.pad(mask, (0, 0, 1, 0)), inactive_prefix=1))

    def act(self, model, obs, state, generator, temperature=1.0):
        if self.config.train.cuda_graph and self._use_graphs and self.device.type == "cuda" and temperature == 1.0:
            actor = self._actors.get(model)
            if actor is None:
                actor = self._actors[model] = Actor(model, self.device, bf16=self.config.train.bf16)
            rows = len(obs["ent"])
            uniform = torch.rand((rows, 2), generator=generator, device="cpu").numpy()
            action, logp, value, shape = actor(obs, uniform, padded_rows=max(8, 1 << (rows - 1).bit_length()))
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

    def rows(self, frames, times, seats, device):
        prepare = ("ent", compact_entities) if self.config.train.compact_learner_entities else None
        return frame_rows(frames, times, seats, device, padded=("events", 2), prepare_field=prepare)

    @staticmethod
    def idle(actions):
        return actions[..., 0] == 0

    @staticmethod
    def selectable_mask(obs_public):
        return obs_public["mask"].any(axis=-1)

    def card_families(self):
        if not hasattr(self, "_card_family"):
            static = self.blueprint()[2].numpy()[:, 1:4]
            self._card_family = np.where(static.sum(-1) > 0, static.argmax(-1), -1)
        return self._card_family

    def extra_metrics(self, current, public, actions):
        position = current.heads[0]
        size = position.legal[..., 1:, :].sum(-1)
        usable = size > 1
        ent = categorical_entropy(position.logits[..., 1:, :]) / size.clamp_min(2).float().log()
        ent = ent.clamp(0.0, 1.0)
        cards = public["cards"][..., :4].long()
        if not hasattr(self, "_card_family_tensor"):
            self._card_family_tensor = torch.as_tensor(self.card_families(), device=cards.device)
            self._deck_card_names = tuple(self.deck or ())
            self._deck_card_ids = cards.new_tensor([self._card_ids[name] for name in self._deck_card_names])
        families = self._card_family_tensor[cards]
        family_masks = families[..., None] == torch.arange(len(CARD_FAMILIES), device=cards.device)
        card_masks = cards[..., None] == self._deck_card_ids
        masks = torch.cat((torch.ones_like(usable[..., None]), family_masks, card_masks), dim=-1)
        masks &= usable[..., None]
        names = ("norm_entropy_pos", *(f"ent_pos_{name}" for name in CARD_FAMILIES),
                 *(f"card_ent_{name}" for name in self._deck_card_names))
        # Each usable hand slot contributes once, independent of the sampled action.
        averages = (ent[..., None] * masks).flatten(0, -2).sum(0) / masks.flatten(0, -2).sum(0)
        return dict(zip(names, averages.unbind(), strict=True),
                    cond_entropy_cmd=categorical_entropy(current.cmd).mean())

    def rollout_metrics(self, rollout):
        active = rollout.active
        if not active.any():
            return {}
        family_table = self.card_families()
        actions = rollout.actions
        steps = len(rollout.frames)
        opp_total = wait_on_opp = active_total = elx8_total = cap_total = 0
        family_hist = np.zeros((3, 576), dtype=np.int64)
        play_counts = np.zeros(len(family_table), dtype=np.int64)
        spell_counts, near_unit, near_any = (np.zeros_like(play_counts) for _ in range(3))
        spell_near = 0
        elixir_played = 0.0
        kinds, flags, tile = self._entity_kinds, self._entity_flags, self._tile_units
        legacy_flags = flags["alive"] | flags["hidden"]
        visible_flags = legacy_flags | flags.get("underground", 0)
        kind_i, side_i, x_i, y_i, flags_i = (ENTITY.index(k) for k in ("kind", "side", "x", "y", "flags"))
        for t in range(steps):
            act_row = np.flatnonzero(active[t])
            if not len(act_row):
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
            played_rows = act_row[played]
            hand = pub["cards"][played_rows, :4]
            card_ids = hand[np.arange(len(play_cmd)), play_cmd]
            elixir_played += float(avail[played].sum())
            np.add.at(play_counts, card_ids, 1)
            fams = family_table[card_ids]
            valid = fams >= 0
            if valid.any():
                np.add.at(family_hist, (fams[valid], play_pos[valid]), 1)
            spells = fams == 2
            if spells.any():
                ids = card_ids[spells]
                np.add.at(spell_counts, ids, 1)
                cells = play_pos[spells]
                sx = (cells % 18) * tile + tile / 2
                sy = (cells // 18) * tile + tile / 2
                ent = pub["ent"][played_rows[spells]]
                kind = ent[:, :, kind_i]
                flag = ent[:, :, flags_i]
                enemy = ent[:, :, side_i] == 1
                chars = kind == kinds["character"]
                units = chars | (kind == kinds.get("building", -1))
                visible_enemy = enemy & ((flag & visible_flags) == flags["alive"])
                dx = ent[:, :, x_i] - sx[:, None]
                dy = ent[:, :, y_i] - sy[:, None]
                dist2 = dx * dx + dy * dy
                within_unit = dist2 <= (2.5 * tile) ** 2
                within_any = dist2 <= (3.0 * tile) ** 2
                np.add.at(near_unit, ids, (visible_enemy & units & within_unit).any(axis=1))
                np.add.at(near_any, ids, (visible_enemy & (units | (kind == kinds["tower"]))
                                         & within_any).any(axis=1))
                legacy_visible = enemy & ((flag & legacy_flags) == flags["alive"])
                spell_near += int((legacy_visible & chars & within_unit).any(axis=1).sum())
        learners = active.any(axis=0)
        learning_seats = int(learners.sum())
        done = rollout.done
        live_steps = ((~np.maximum.accumulate(done, axis=0)) | done).sum()
        names = self.deck
        if names is None:
            deck_ids = np.unique(rollout.frames[0].public["cards"][learners, 5:])
            names = tuple(self._card_names[i] for i in deck_ids if i)
        out = dict(match_duration_s=float(live_steps / max(1, done.shape[1]) * DECISION_SECONDS),
                   card_plays={name: float(play_counts[self._card_ids[name]] / learning_seats) for name in names})
        plays = int(play_counts.sum())
        if plays:
            out["elixir_at_play"] = elixir_played / plays
        if active_total:
            out["elixir8_fraction"] = float(elx8_total / active_total)
            out["at_cap"] = float(cap_total / active_total)
        if opp_total:
            out["active_wait"] = float(wait_on_opp / opp_total)
        total_plays = int(family_hist.sum())
        if total_plays:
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
            for idx, name in enumerate(CARD_FAMILIES):
                n = int(family_hist[idx].sum())
                out[f"family_{name}_share"] = float(n / total_plays)
                spatial(family_hist[idx], f"play_{name}")
        spell_casts = int(spell_counts.sum())
        if spell_casts:
            out["spell_near_enemy_rate"] = spell_near / spell_casts
            for idx in np.flatnonzero(spell_counts):
                name = self._card_names[idx]
                out[f"spell_near_unit_{name}"] = float(near_unit[idx] / spell_counts[idx])
                out[f"spell_near_any_{name}"] = float(near_any[idx] / spell_counts[idx])
        return out

    def auxiliary(self, pred, private, targets, index, mask):
        self.last_aux_metrics = {}
        return auxiliary(pred, targets, index, mask, self.device, metrics=self.last_aux_metrics)

    def prepare_update(self, model, update: int) -> None:
        cfg = self.config.selfplay
        if cfg.prior_mode == "game_default" and cfg.prior_decay_updates > 0:
            floor = 0.020 * scale("cosine", update, cfg.prior_decay_updates)
            model.slot_floor.fill_(floor)

    def prior_alphas(self, update):
        horizon = self.config.selfplay.prior_decay_updates
        if not horizon:
            return 0.02, 0.005, 0.005
        decay = scale("cosine", update, horizon)
        tail = self.config.selfplay.slot_kl_tail
        return (0.015 * decay, tail + (CR_SLOT_KL_INITIAL - tail) * decay,
                0.010 * scale("cosine", update, max(1, round(horizon * 0.625))))

    def schedule_metrics(self, model, update):
        if self.config.selfplay.prior_mode != "game_default":
            return {}
        return dict(zip(("prior_cmd_alpha", "prior_slot_alpha", "prior_pos_alpha"),
                        self.prior_alphas(update), strict=True), slot_floor=float(model.slot_floor.item()))

    def prior(self, model, tree, old, *, update: int = 0):
        cfg = self.config.selfplay
        if cfg.prior_mode == "none":
            return tree.cmd.new_zeros(())
        horizon = cfg.prior_decay_updates
        cmd_alpha, slot_alpha, pos_alpha = self.prior_alphas(update)
        if cmd_alpha == slot_alpha == pos_alpha == 0:
            return tree.cmd.new_zeros(())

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
