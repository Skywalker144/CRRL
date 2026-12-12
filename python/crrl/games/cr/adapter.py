"""CR observations, public policies and graph-backed inference."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ...config import CR_SLOT_KL_INITIAL, Config
from ...core.action_space import (ActionTree, Head, categorical_entropy, categorical_kl, chosen,
                                  logsumexp, row, weighted)
from ...core.schedules import scale
from ..base import MetricRatio, PolicyOutput, Prediction, frame_rows, to_device
from .actor import Actor, actor_forward, sample_heads
from .arena import DECISION_SECONDS, OBS_VERSION, V5_FEATURE_REVISION, V5_OBS_VERSION, _packing, packing_backend
from .architectures import BattleNetV4
from .battle import CommandCritic
from .battlenet_v5 import BattleNetV5, V5Auxiliary, spatial_layout
from .bots import available_bots
from .catalog import CLASSIC6, CLASSIC_DECKS, FIELDS, Catalog, digest as descriptor_digest, pool_names
from .parallel import ArenaSession
from .runtime import prepare_runtime
from .privileged_critic import PrivilegedCritic
from .targets import auxiliary, v5_auxiliary

CARD_FAMILIES = ("troop", "building", "spell")


def tensors(obs, device):
    return {k: to_device(v, device) for k, v in obs.items()}


def compact_entities(entities):
    # Only a common suffix of invalid IDs is dispensable. Live rows beyond
    # the attention limit still contribute to the spatial grid.
    used = np.flatnonzero((entities[..., 0] > 0).any(axis=0))
    width = (int(used[-1]) // 8 + 1) * 8 if len(used) else 8
    return np.ascontiguousarray(entities[:, :width])


DEAL_VERSION = 3


def observation_version(config):
    return V5_OBS_VERSION if config.network.arch == "battlenet_v5" else OBS_VERSION


def observation_contract(model):
    return (getattr(model, "observation_version", OBS_VERSION), getattr(model, "enemy_elixir_input", True),
            getattr(model, "frame_hidden", None) is None)


def initial_frame_state(model, rows, device):
    hidden = getattr(model, "frame_hidden", None)
    return torch.zeros((rows, 2, hidden), dtype=torch.float32, device=device) if hidden is not None else None


def arena_model_identity(arena, version=OBS_VERSION):
    descriptors = arena.catalog.descriptor_signature
    if version == V5_OBS_VERSION:
        descriptors = descriptor_digest((descriptors, arena.catalog.public_unit_cost, arena.v.buff_names,
                                         arena.catalog.buff_matrix(arena.v.buff_names).tolist()))
    identity = {"game": "cr", "obs": version, "data": arena.v.data_version,
                "vocabulary": arena.v.vocabulary_hash, "content_sha": arena.v.content_sha,
                "mask_version": arena.v.metadata["mask_version"], "descriptors": descriptors}
    if version == V5_OBS_VERSION:
        identity["features"] = V5_FEATURE_REVISION
    return identity


def arena_identity(arena, deck, pool, version=OBS_VERSION):
    return dict(model=arena_model_identity(arena, version), deck=deck, pool=pool,
                deal_version=DEAL_VERSION, catalog=arena.catalog.signature,
                pool_names=list(arena.catalog.names))


def model_inputs(arena, version=OBS_VERSION):
    names = ("", *arena.v.vocabulary)
    common = (len(names) - 1, torch.from_numpy(arena.audited_ids),
              torch.from_numpy(arena.catalog.matrix(names)),
              torch.from_numpy(arena.catalog.matrix(names, entity=True, public_effects=True)))
    if version == V5_OBS_VERSION:
        return (*common, torch.from_numpy(arena.catalog.buff_matrix(arena.v.buff_names)))
    return common


def make_model(config, vocab, candidate_ids, card_static, entity_static, buffs=None):
    n = config.network
    if n.arch == "battlenet_v5":
        if buffs is None:
            raise ValueError("BattleNetV5 requires the runtime buff vocabulary")
        return BattleNetV5(config, vocab, candidate_ids, card_static, entity_static, buffs)
    model = BattleNetV4(vocab, n.width, n.layers, n.heads, len(FIELDS), candidate_ids=candidate_ids,
                        game_prior=config.selfplay.prior_mode == "game_default", auxiliary=n.auxiliary,
                        wait_reference=0.94 if config.selfplay.prior_decay_updates else 0.93)
    model.card_static.copy_(card_static)
    model.entity_static.copy_(entity_static)
    return model


def hand_ids(obs):
    deck = obs["own_deck"]
    slots = obs["hand_to_deck"]
    if isinstance(deck, np.ndarray):
        return np.where(slots >= 0, np.take_along_axis(deck, slots.clip(min=0), axis=-1), 0)
    return deck.gather(-1, slots.long().clamp_min(0)).masked_fill(slots < 0, 0)


class Adapter:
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
        # Keep the historical periodic evaluation panel and budget unchanged.
        self.bots = tuple(name for name in available_bots(self.catalog.names) if name != "HeuristicBot")
        self._blueprint = None
        self._actors = {}

    def blueprint(self):
        if self._blueprint is None:
            session = self.session(1, self.config.run.seed)
            try:
                arena = session.arena
                names = ("", *arena.v.vocabulary)
                self._card_ids = {name: idx for idx, name in enumerate(names) if name}
                self._card_names = names
                self._identities = {v: arena_identity(arena, self.config.environment.deck,
                                                      self.config.environment.pool, v)
                                    for v in (OBS_VERSION, V5_OBS_VERSION)}
                self._blueprint = model_inputs(arena, V5_OBS_VERSION)
            finally:
                session.close()
        return self._blueprint if observation_version(self.config) == V5_OBS_VERSION else self._blueprint[:4]

    def identity(self):
        self.blueprint()
        return self._identities[observation_version(self.config)]

    def model_identity(self):
        return self.identity()["model"]

    def model_identity_for(self, config):
        self.blueprint()
        return self._identities[observation_version(config)]["model"]

    def evaluation_identity(self):
        if not hasattr(self, "_evaluation_identity"):
            runtime = prepare_runtime()
            jars = {path.name: sha256(path.read_bytes()).hexdigest()
                    for path in sorted((runtime.install / "lib").glob("*.jar"))}
            gpu = (torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None)
            self.blueprint()
            cr = Path(__file__).resolve().parent
            package = cr.parents[1]
            sources = [cr / f"{name}.py" for name in ("actor", "adapter", "arena", "architectures", "battle",
                                                     "battlenet_v5", "parallel")]
            sources += [package / "core/action_space.py", package / "evaluation.py", package / "games/base.py"]
            implementation = {str(path.relative_to(package)): sha256(path.read_bytes()).hexdigest()
                              for path in sources}
            self._evaluation_identity = dict(environment=self._identities[OBS_VERSION],
                                             views=[self._identities[v]["model"] for v in (OBS_VERSION, V5_OBS_VERSION)],
                                             implementation=implementation, jars=jars, torch=str(torch.__version__),
                                             device=str(self.device), gpu=gpu, bf16=self.config.train.bf16)
        backend = packing_backend()
        if backend == "native" and not hasattr(self, "_native_packer_digest"):
            self._native_packer_digest = sha256(Path(_packing.__file__).read_bytes()).hexdigest()
        packer = dict(backend=backend, binary=self._native_packer_digest) if backend == "native" else dict(backend=backend)
        return {**self._evaluation_identity, "packer": packer, "v5_spatial_layout": spatial_layout()}

    def model(self, config=None):
        self.blueprint()
        source = config or self.config
        inputs = self._blueprint if observation_version(source) == V5_OBS_VERSION else self._blueprint[:4]
        return make_model(source, *inputs)

    def privileged_critic(self):
        if observation_version(self.config) != V5_OBS_VERSION:
            return None
        vocab, _, card, entity, buffs = self.blueprint()
        return PrivilegedCritic(vocab, card, entity, buffs)

    def value_prediction(self, model, private, public):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            return model(private, public)

    def critic(self):
        if self.config.selfplay.cf_regret_weight:
            return CommandCritic(self.blueprint()[0], self.config.network.width)
        return None

    def training_critic(self, model, private, pred):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            return model(pred.command_features, private)

    def session(self, games, seed, *, training=False, shaping=None, opening=None):
        return ArenaSession(self, games, seed, training, shaping=shaping, opening=opening)

    def training_session(self, games, seed, *, shaping):
        return self.session(games, seed, training=True, shaping=shaping)

    def drop_actors(self, models):
        dropped = [model for model in models if model in self._actors]
        if dropped and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        for model in dropped:
            actor = self._actors.pop(model, None)
            if actor is not None:
                actor.close(synchronize=False)

    def clear_actors(self, keep):
        self.drop_actors(model for model in self._actors if model not in keep)

    @staticmethod
    def distribution(cmd, pos, mask, *, normalized=False):
        active = mask.any(-1)
        legal = F.pad(active, (1, 0), value=True)
        if normalized:
            # The net and CUDA Graph actor already use normalized log probabilities.
            wait = F.pad(pos.new_zeros((*pos.shape[:-2], 1, 1)), (0, pos.shape[-1] - 1), value=-torch.inf)
            head = Head(torch.cat((wait, pos), dim=-2), F.pad(active, (1, 0)),
                        F.pad(mask, (0, 0, 1, 0)), inactive_prefix=1)
            return ActionTree(cmd, legal, (head,))
        head = Head(F.pad(pos, (0, 0, 1, 0)), F.pad(active, (1, 0)),
                    F.pad(mask, (0, 0, 1, 0)), inactive_prefix=1)
        return ActionTree.from_logits(cmd, legal, head)

    def act_group(self, model, obs, seats, generator, temperature=1.0, *, frame_state=None):
        return self.act(model, obs, generator, temperature, seats=seats, frame_state=frame_state)

    def actor(self, model):
        actor = self._actors.get(model)
        if actor is None:
            actor = self._actors[model] = Actor(model, self.device, bf16=self.config.train.bf16)
        return actor

    def replay_frame(self, model, obs, seats, frame_state, *, policy=False, capture=None):
        mode = "policy" if policy else "state"
        if capture is None:
            capture = self.config.train.cuda_graph and self.config.train.behavior_temperature == 1
        if capture and self.device.type == "cuda":
            capacity = max(8, 1 << (len(seats) - 1).bit_length())
            out = self.actor(model)(obs, np.zeros((len(seats), 2), np.float32), padded_rows=capacity,
                                    seats=seats, frame_state=frame_state, mode=mode)
        else:
            z = {key: to_device(field[seats], self.device) for key, field in obs.items()}
            out = actor_forward(model, z, frame_state, self.config.train.bf16, frame_state, mode)
        if policy:
            cmd, pos, mask, state = out
            return self.distribution(cmd, pos, mask, normalized=True), state
        return out[0]

    def act(self, model, obs, generator, temperature=1.0, *, uniforms=None, graph_rows=None, seats=None,
            frame_state=None):
        capture = graph_rows is not None or self.config.train.cuda_graph
        if capture and self.device.type == "cuda" and temperature == 1.0:
            actor = self.actor(model)
            rows = len(obs["ent"]) if seats is None else len(seats)
            if uniforms is None:
                uniforms = torch.rand((rows, 2), generator=generator, device="cpu")
            capacity = graph_rows or max(8, 1 << (rows - 1).bit_length())
            action, logp, value, shape, *memory = actor(obs, uniforms.numpy(), padded_rows=capacity,
                                                       seats=seats, frame_state=frame_state)
            return PolicyOutput(action, logp, value, shape=shape, frame_state=memory[0] if memory else None)
        if seats is not None:
            obs = {key: value[seats] for key, value in obs.items()}
        pred = self.forward(model, tensors(obs, self.device), rollout=True, frame_state=frame_state)
        cmd = pred.policy.cmd
        pos = pred.policy.heads[0].logits[..., 1:, :]
        behavior = None
        if temperature <= torch.finfo(cmd.dtype).tiny:
            actions = pred.policy.sample(temperature=0)
            behavior = torch.zeros_like(actions, dtype=cmd.dtype)
        else:
            if uniforms is None:
                uniforms = torch.rand((len(cmd), 2), generator=generator, device="cpu")
            uniforms = uniforms.to(cmd.device)
            if temperature != 1:
                cmd = ((cmd - cmd.amax(-1, keepdim=True)) / temperature).log_softmax(-1)
                pos = ((pos - pos.amax(-1, keepdim=True)) / temperature).log_softmax(-1)
            c, g = sample_heads(cmd, pos, uniforms)
            actions = torch.stack((c, g.masked_fill(c == 0, 0)), -1)
            if temperature != 1:
                behavior = torch.stack((chosen(cmd, c), chosen(row(pos, (c - 1).clamp_min(0)), g)
                                        .masked_fill(c == 0, 0)), -1)
        return PolicyOutput(actions, pred.policy.selected(actions)[0],
                            pred.value.sigmoid() if pred.value is not None else None, shape=pred.shape,
                            behavior_logp=behavior, frame_state=pred.frame_state)

    def forward(self, model, obs, *, auxiliary=False, with_command_features=False, rollout=False,
                frame_state=None):
        with_value = getattr(model, "rollout_values", True) or (not rollout and auxiliary)
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            args = dict(with_aux=auxiliary, with_shape=True, with_command_features=with_command_features,
                        with_value=with_value)
            if frame_state is None:
                outputs = model(obs, **args)
            else:
                outputs, frame_state = model(obs, frame_state=frame_state, **args)
        return self.prediction(outputs, with_command_features, frame_state)

    def prediction(self, outputs, with_command_features, frame_state=None, rows=None):
        cmd, pos, value, mask, *extra = outputs
        features = extra.pop() if with_command_features else None
        aux = extra[0] if len(extra) == 2 else ()
        if rows is not None:
            cmd, pos, mask = cmd[rows], pos[rows], mask[rows]
            value = value[rows] if value is not None else None
            features = features[rows] if features is not None else None
            if aux:
                aux = V5Auxiliary(*(x[rows] for x in aux))
        return Prediction(self.distribution(cmd, pos, mask, normalized=True), value,
                          aux=aux, shape=extra[-1], command_features=features, frame_state=frame_state)

    def forward_chunk(self, model, public, state, live, rows, *, auxiliary=False, with_command_features=False):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            outputs, states = model.forward_chunk(public, state, live, with_aux=auxiliary,
                                                   with_command_features=with_command_features)
        return self.prediction(outputs, with_command_features, states, rows)

    def burn_in(self, model, public, state, live):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            _, states = model.forward_chunk(public, state, live, state_only=True)
        return states[-1]

    def forward_policy(self, model, obs):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.config.train.bf16):
            cmd, pos, _, mask = model(obs, with_value=False)
        return self.distribution(cmd, pos, mask, normalized=True)

    def rows(self, frames, times, seats, device):
        compact = self.config.train.compact_learner_entities
        v5 = observation_version(self.config) == V5_OBS_VERSION
        prepare = ("ent", compact_entities) if compact and not v5 else None
        return frame_rows(frames, times, seats, device, padded=("events", 2), prepare_field=prepare,
                          compact=compact and v5)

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

    @staticmethod
    def branch_metrics(current, old, kl, entropy, shares, choice):
        # H(cmd) = H(gate) + P(play) H(slot | play), likewise for reverse KL.
        def gate(tree):
            return torch.stack((tree.cmd[..., 0], tree.cmd[..., 1:].logsumexp(-1)), -1)

        gate_now = gate(current)
        gate_kl = categorical_kl(gate_now, gate(old))
        gate_h = categorical_entropy(gate_now)
        totals = torch.stack((gate_kl, kl[0] - gate_kl, kl[1], gate_h, entropy[0] - gate_h, shares[1], choice))
        g, s, p, h, slot_h, plays, count = (totals * choice).sum(-1).unbind()
        return dict(anchor_kl_gate=MetricRatio(g, count), anchor_kl_slot=MetricRatio(s, count),
                    anchor_kl_pos=MetricRatio(p, count), policy_play_prob=MetricRatio(plays, count),
                    cond_kl_slot=MetricRatio(s, plays), cond_kl_pos=MetricRatio(p, plays),
                    cond_entropy_gate=MetricRatio(h, count), cond_entropy_slot=MetricRatio(slot_h, plays))

    def extra_metrics(self, current, public, actions, *, conditional_entropies=None):
        position = current.heads[0]
        size = position.legal[..., 1:, :].sum(-1)
        usable = size > 1
        entropy = (categorical_entropy(position.logits[..., 1:, :]) if conditional_entropies is None
                   else conditional_entropies[0][..., 1:])
        ent = entropy / size.clamp_min(2).float().log()
        ent = ent.clamp(0.0, 1.0)
        cards = hand_ids(public).long()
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
        numerators = (ent[..., None] * masks).flatten(0, -2).sum(0)
        supports = masks.flatten(0, -2).sum(0)
        metrics = {name: MetricRatio(numerator, support) for name, numerator, support in
                   zip(names, numerators.unbind(), supports.unbind(), strict=True)}
        if actions is not None:
            cmd = actions[..., 0]
            selected = (cmd > 0) & chosen(usable, (cmd - 1).clamp_min(0))
            actual = chosen(entropy, (cmd - 1).clamp_min(0))
            metrics["sampled_pos_entropy"] = MetricRatio((actual * selected).sum(), selected.sum())
        return metrics

    def rollout_metrics(self, rollout):
        active = rollout.active
        if not active.any():
            return {}
        family_table = self.card_families()
        actions = rollout.actions
        steps = len(rollout.frames)
        classic = self.deck is None and self.config.environment.deck == "classic6"
        cap_by_seat = np.zeros(active.shape[1], dtype=np.int64) if classic else None
        opp_total = wait_on_opp = active_total = elx8_total = cap_total = 0
        family_hist = np.zeros((3, 576), dtype=np.int64)
        play_counts = np.zeros(len(family_table), dtype=np.int64)
        elixir_played = 0.0
        for t in range(steps):
            act_row = np.flatnonzero(active[t])
            if not len(act_row):
                continue
            frame = rollout.frames[t]
            pub = frame.public
            cmd = actions[t, act_row, 0]
            pos = actions[t, act_row, 1]
            active_total += len(cmd)
            scalars = pub["scalars"][act_row]
            avail = (scalars[:, 1].astype(np.float32) - scalars[:, 2].astype(np.float32)) * 10.0
            elx8_total += int((avail >= 8.0).sum())
            at_cap = frame.at_cap[act_row]
            cap_total += int(at_cap.sum())
            if cap_by_seat is not None:
                cap_by_seat[act_row] += at_cap
            has_card = pub["mask"][act_row].any(axis=-1)
            opp_total += int(has_card.sum())
            wait_on_opp += int((has_card & (cmd == 0)).sum())
            played = cmd > 0
            if not played.any():
                continue
            play_cmd = cmd[played] - 1
            play_pos = pos[played]
            played_rows = act_row[played]
            hand = hand_ids(pub)[played_rows]
            card_ids = hand[np.arange(len(play_cmd)), play_cmd]
            elixir_played += float(avail[played].sum())
            np.add.at(play_counts, card_ids, 1)
            fams = family_table[card_ids]
            valid = fams >= 0
            if valid.any():
                np.add.at(family_hist, (fams[valid], play_pos[valid]), 1)
        decisions = active.sum(axis=0) if classic else None
        learners = decisions > 0 if classic else active.any(axis=0)
        learning_seats = int(learners.sum())
        done = rollout.done
        live_steps = ((~np.maximum.accumulate(done, axis=0)) | done).sum()
        own_decks = rollout.frames[0].public["own_deck"] if self.deck is None else None
        names = self.deck
        if names is None:
            deck_ids = np.unique(own_decks[learners])
            names = tuple(self._card_names[i] for i in deck_ids if i)
        out = dict(match_duration_s=float(live_steps / max(1, done.shape[1]) * DECISION_SECONDS),
                   card_plays={name: float(play_counts[self._card_ids[name]] / learning_seats) for name in names})
        if classic:
            finished = learners & done.any(axis=0)
            deck_score, deck_at_cap = {}, {}
            for deck in CLASSIC6:
                cards = sorted(self._card_ids[card] for card in CLASSIC_DECKS[deck])
                seats = (own_decks == cards).all(axis=1)
                frames = decisions[seats].sum()
                if frames:
                    deck_at_cap[deck] = float(cap_by_seat[seats].sum() / frames)
                completed = finished & seats
                if rollout.scores is not None and completed.any():
                    deck_score[deck] = float(rollout.scores[completed].mean())
            out.update(deck_score=deck_score, deck_at_cap=deck_at_cap)
        plays = int(play_counts.sum())
        out["play_decisions"] = plays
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
        return out

    def auxiliary(self, pred, private, targets, index, mask):
        self.last_aux_metrics = {}
        if not hasattr(self, "_active_cards"):
            audited = self.blueprint()[1]
            active = torch.tensor([self._card_ids[name] for name in self.catalog.names])
            self._candidate_ids = audited.to(self.device)
            self._active_cards = torch.isin(audited, active).to(self.device)
        if isinstance(pred.aux, V5Auxiliary):
            if not hasattr(self, "_spatial_pos_weights"):
                self._spatial_pos_weights = torch.tensor(self.config.train.spatial_pos_weights * 2,
                                                         device=self.device, dtype=torch.float32)[:, None]
            return v5_auxiliary(pred, targets, index, self.device, self._candidate_ids,
                                self._active_cards, metrics=self.last_aux_metrics, train=self.config.train,
                                spatial_pos_weights=self._spatial_pos_weights)
        return auxiliary(pred, targets, index, mask, self.device, self._candidate_ids,
                         self._active_cards, metrics=self.last_aux_metrics)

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
        slot = tree.cmd[..., 1:]
        timing_kl = slot_kl = position_kl = tree.cmd.new_zeros(())
        if cmd_alpha or pos_alpha:
            has_card = count.squeeze(-1) > 0
            choices = has_card.sum().clamp_min(1)
        if cmd_alpha:
            if horizon:
                timing = torch.stack((tree.cmd[..., 0], logsumexp(slot, -1)), -1)
                reference = tree.cmd.new_tensor((model.wait_reference, 1 - model.wait_reference)).log()
            else:
                timing = tree.cmd
                wait = torch.where(count > 0, model.wait_reference, 1.0)
                ref = torch.cat((wait, legal * ((1 - wait) / count.clamp_min(1))), -1)
                reference = ref.masked_fill(ref == 0, 1).log().masked_fill(ref == 0, -torch.inf)
            timing_kl = (categorical_kl(timing, reference) * has_card).sum() / choices
        if pos_alpha:
            size = tree.heads[0].legal[..., 1:, :].sum(-1)
            uniform = tree.uniforms()
            position_kl = categorical_kl(tree.heads[0].logits[..., 1:, :], uniform.heads[0].logits[..., 1:, :])
            normalized = position_kl / size.clamp_min(2).float().log()
            old_slot = old.cmd[..., 1:]
            if horizon:
                normalized = normalized.masked_fill(size <= 1, 0)
                old_slot = old_slot.detach()
            position_kl = (weighted(old_slot.exp(), normalized).sum(-1) * has_card).sum() / choices
        elif tree.heads[0].logits.requires_grad:
            # Preserve an explicit zero placement gradient without evaluating the prior.
            position_kl = tree.heads[0].logits[..., :0].sum()
        if slot_alpha:
            multi = count.squeeze(-1) >= 2
            safe_slot = slot.masked_fill(count == 0, 0)
            cond = (safe_slot - safe_slot.logsumexp(-1, keepdim=True)).masked_fill(~legal, -torch.inf)
            uniform_slot = (-count.clamp_min(1).float().log()).expand_as(cond).masked_fill(~legal, -torch.inf)
            slot_kl = (categorical_kl(uniform_slot, cond) * multi).sum() / multi.sum().clamp_min(1)
        return cmd_alpha * timing_kl + slot_alpha * slot_kl + pos_alpha * position_kl
