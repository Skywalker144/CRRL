"""BattleNetV5 public encoding and factorized policy."""

import math
import os
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ...core.action_space import categorical_entropy, masked_logs
from .architectures import BOARD, CELLS, BattleNetV4, conv3, pooling
from .arena import V5_SCALARS
from .architectures import BattleNetV4Block
from .battle import AUX_HORIZONS, MAX_ENTITY_TOKENS, PublicFeatures, command_logs


def spatial_layout():
    layout = os.environ.get("CRRL_V5_SPATIAL_LAYOUT", "nchw")
    if layout not in {"nchw", "channels_last"}:
        raise ValueError("CRRL_V5_SPATIAL_LAYOUT must be nchw or channels_last")
    return layout


class V5Auxiliary(NamedTuple):
    resources: torch.Tensor
    cards: torch.Tensor
    cycle: torch.Tensor
    towers: torch.Tensor
    spatial: torch.Tensor
    value: torch.Tensor
    entity: torch.Tensor


def rotate_2d(x, cos, sin):
    spatial, content = x.split((16, 16), -1)
    a, b = spatial.reshape(*spatial.shape[:-1], 8, 2).unbind(-1)
    spatial = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
    return torch.cat((spatial, content), -1)


class SpatialAttention(BattleNetV4Block):
    def forward(self, x, mask, cos, sin):
        batch, tokens, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, tokens, 3, self.heads, 32).permute(2, 0, 3, 1, 4)
        q, k = rotate_2d(q, cos.to(q.dtype), sin.to(q.dtype)), rotate_2d(k, cos.to(k.dtype), sin.to(k.dtype))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape(batch, tokens, width))
        return x + self.ff(x)


def board_prior(x, y):
    river = (y >= 15) & (y < 17)
    left = river & (x >= 2) & (x < 5)
    right = river & (x >= 13) & (x < 16)
    terrain = torch.stack((river & ~(left | right), left, right)).float()
    centers = ((9, 3), (3.5, 6.5), (14.5, 6.5), (9, 29), (3.5, 25.5), (14.5, 25.5))
    towers = torch.stack([((x + .5 - cx).abs() < (2 if i % 3 == 0 else 1.5)) &
                          ((y + .5 - cy).abs() < (2 if i % 3 == 0 else 1.5))
                          for i, (cx, cy) in enumerate(centers)]).float()
    return terrain, towers


class V5Encoder(PublicFeatures, nn.Module):
    """Shared encoding operations with independently owned Actor or Critic weights."""

    cell_segments = BattleNetV4.cell_segments
    reduce_cells = staticmethod(BattleNetV4.reduce_cells)

    def __init__(self, vocab, width, layers, heads, card, entity, buffs):
        super().__init__()
        self.width = width
        self.embed_dim = 24 + card.shape[1]
        self.word = nn.Embedding(vocab + 1, 24, padding_idx=0)
        self.register_buffer("card_static", card.clone(), persistent=False)
        self.register_buffer("entity_static", entity.clone(), persistent=False)
        self.register_buffer("buff_static", buffs.clone(), persistent=False)
        self.register_buffer("bits", torch.arange(8, dtype=torch.uint8), persistent=False)
        self.register_buffer("flags", torch.arange(12), persistent=False)
        self.register_buffer("event_bits", torch.arange(4), persistent=False)
        self.register_buffer("cell_offsets", torch.arange(3 * CELLS + 1), persistent=False)
        self.register_buffer("board_units", torch.tensor((18000., 32000.)), persistent=False)
        self.register_buffer("board_shape", torch.tensor((18., 32.)), persistent=False)
        self.register_buffer("rope_freq", math.pi * torch.tensor((.5, 1., 2., 4.)), persistent=False)
        self.register_entity_scale()
        y, x = torch.meshgrid(torch.arange(32), torch.arange(18), indexing="ij")
        coords = 2 * (torch.stack((x, y)).float() + .5) / self.board_shape[:, None, None] - 1
        self.register_buffer("coords", coords, persistent=False)
        terrain, towers = board_prior(x, y)
        self.register_buffer("terrain", terrain, persistent=False)
        self.register_buffer("towers", towers, persistent=False)
        # Adaptive pooling windows may overlap when a board axis is not divisible by six.
        i = torch.arange(6)
        def centers(size):
            return ((i * size // 6 + ((i + 1) * size + 5) // 6) / size) - 1
        ry, rx = torch.meshgrid(centers(32), centers(18), indexing="ij")
        self.register_buffer("region_xy", torch.stack((rx, ry), -1).flatten(0, 1), persistent=False)
        entity_dim = self.embed_dim + 18 + 12 + 6 + 4 + 3 * (buffs.shape[1] + 3)
        self.unit_token = nn.Sequential(nn.Linear(entity_dim, 160), nn.SiLU(), nn.Linear(160, width))
        self.local_unit = nn.Sequential(nn.Linear(entity_dim, 32), nn.SiLU(), nn.Linear(32, 16), nn.ReLU())
        self.pending = nn.Linear(self.embed_dim + 3, 8)
        self.stem = nn.Sequential(nn.Conv2d(125, 32, 1), nn.SiLU(), conv3(32, 32), nn.SiLU())
        self.region = nn.Linear(32, width)
        self.entity_role = nn.Parameter(torch.zeros(width))
        self.region_role = nn.Parameter(torch.zeros(36, width))
        self.blocks = nn.ModuleList(SpatialAttention(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def entity_features(self, ent, timers):
        e = ent.float()
        legacy = e[..., 1:19].clone()
        legacy[..., 9] = timers[..., 0]
        legacy[..., 13] = timers[..., 1]
        known = (ent[..., 7] >= 0) & (ent[..., 8] > 0)
        hp = e[..., 7].clamp_min(0) / e[..., 8].clamp_min(1)
        flags = ((ent[..., 9, None].long() >> self.flags) & 1).float()
        buff_ids = ent[..., 22:25].long() + 1
        showing = (buff_ids > 0) & (ent[..., -1:] > 0)
        duration = timers[..., 4:]
        buff = torch.cat((self.buff_static[buff_ids.clamp_min(0)],
                          (duration.clamp_min(0).float().log1p() / 12)[..., None],
                          (duration == -1)[..., None], showing[..., None]), -1)
        buff = (buff * showing[..., None]).flatten(-2)
        extras = torch.stack((known, ent[..., 0] == 0, hp.clamp(0, 1), e[..., 19] / 100,
                              e[..., 20] / 100, e[..., 21] / 3), -1)
        times = timers[..., :4].clamp_min(0).float().log1p() / 12
        return torch.cat((self.embed(ent[..., 0].long(), entity=True),
                          (legacy / self.entity_scale).clamp(-4, 4), flags, extras, times, buff), -1)

    def cells(self, xy):
        x, y = xy.long().unbind(-1)
        return y.clamp(0, 31) * 18 + x.clamp(0, 17)

    def prepare_inputs(self, z, *, decode_units=True):
        ent = z["ent"]
        valid = ent[..., -1] != 0
        cells = self.cells(ent[..., 3:5].float() / 1000)
        return {**z, "board_layout": (
            self.cell_segments((3 * cells + ent[..., 2].long().clamp(0, 2)).masked_fill(~valid, 3 * CELLS),
                               3 * CELLS),
            self.cell_segments(z["pending_cell"].long(), CELLS),
            self.cell_segments(cells[:, :MAX_ENTITY_TOKENS].masked_fill(~valid[:, :MAX_ENTITY_TOKENS], CELLS),
                               CELLS) if decode_units else None,
        )}

    def encode_board(self, z, hp, *, decode_units=True):
        if "board_layout" not in z:
            z = self.prepare_inputs(z, decode_units=decode_units)
        entities, pending, tokens = z["board_layout"]
        ent = z["ent"]
        features = self.entity_features(ent, z["timers"])
        batch = len(ent)
        local = self.local_unit(features)
        sums, maxima = self.reduce_cells(local, *entities, peak=True)
        counts = entities[1].diff(dim=1).reshape(batch, CELLS, 3)[..., :2].float().log1p()
        queued = self.pending(torch.cat((self.embed(z["pending_card"].long()), z["pending_state"].float()), -1))
        queued = self.reduce_cells(queued, *pending)
        occupied = self.towers[None] * (hp > 0)[..., None, None]
        prior = torch.cat((self.coords.expand(batch, -1, -1, -1),
                           self.terrain.expand(batch, -1, -1, -1), occupied,
                           self.towers[None] * hp[..., None, None]), 1)
        grid = torch.cat((sums.reshape(batch, CELLS, -1), maxima.reshape(batch, CELLS, -1),
                          counts, queued, z["overflow"].flatten(2).transpose(1, 2),
                          prior.flatten(2).transpose(1, 2)), -1)
        grid = self.stem(grid.to(local.dtype).reshape(batch, *BOARD, -1).permute(0, 3, 1, 2))
        unit = ent[:, :MAX_ENTITY_TOKENS]
        visible = unit[..., -1] != 0
        unit_token = self.unit_token(features[:, :MAX_ENTITY_TOKENS]) + self.entity_role
        region = self.region(F.adaptive_avg_pool2d(grid, (6, 6)).flatten(2).transpose(1, 2)) + self.region_role
        coords = (2 * unit[..., 3:5].float() / self.board_units - 1).masked_fill(~visible[..., None], 0)
        spatial = torch.cat((coords, self.region_xy.expand(batch, -1, -1)), 1)
        return grid, torch.cat((unit_token, region), 1), F.pad(visible, (0, 36), value=True), spatial, tokens

    def attend(self, tokens, valid, xy):
        angle = (xy[..., None].float() * self.rope_freq).flatten(-2)
        cos, sin = angle.cos()[:, None], angle.sin()[:, None]
        for block in self.blocks:
            tokens = block(tokens, valid[:, None, None], cos, sin)
        return self.norm(tokens)


def masked_spatial_statistics(raw, legal):
    count = legal.sum(-1)
    empty = count == 0
    logp = masked_logs(raw, legal)
    safe = raw.float().masked_fill(~legal, -torch.inf).masked_fill(empty[..., None], 0)
    peak = safe.amax(-1).masked_fill(empty, 0)
    energy = (safe.logsumexp(-1) - count.clamp_min(1).float().log()).masked_fill(empty, 0)
    entropy = (categorical_entropy(logp) / count.clamp_min(2).float().log()).masked_fill(count <= 1, 0)
    return logp, torch.stack((peak.tanh(), energy.tanh(), entropy), -1)


class BattleNetV5(nn.Module):
    observation_version = 5
    rollout_values = False

    def __init__(self, config, vocab, candidate_ids, card, entity, buffs):
        super().__init__()
        n = config.network
        self.width, self.auxiliary = n.width, n.auxiliary
        self.value_distilled = n.auxiliary and config.train.auxiliary_weight > 0
        self.enemy_elixir_input = config.enemy_elixir_input()
        self.frame_hidden = n.frame_hidden if n.memory_mode == "frame_lstm" else None
        self.encoder = V5Encoder(vocab, n.width, n.layers, n.heads, card, entity, buffs)
        self.register_buffer("candidate_ids", candidate_ids.long().clone(), persistent=False)
        game_prior = config.selfplay.prior_mode == "game_default"
        self.wait_reference = (0.94 if config.selfplay.prior_decay_updates else 0.93) if game_prior else None
        self.register_buffer("slot_floor", torch.tensor(0.01 if game_prior else 0.0))
        width = n.width
        emb = self.encoder.embed_dim
        self.state = nn.Linear(V5_SCALARS + int(self.enemy_elixir_input), width)
        self.own = nn.Linear(emb + 8, width)
        self.enemy = nn.Linear(emb + 5, width)
        if self.frame_hidden is None:
            self.event = nn.Sequential(nn.Linear(emb + 12, 64), nn.SiLU(), nn.Linear(64, width))
            self.event_lstm = nn.LSTM(width, width, batch_first=True) if n.memory_mode == "event_lstm" else None
            self.history_norm = nn.LayerNorm(width)
            if self.event_lstm is not None:
                with torch.no_grad():
                    self.event_lstm.bias_ih_l0[width:2 * width].fill_(1.5)
                    self.event_lstm.bias_hh_l0[width:2 * width].zero_()
            self.roles = nn.Parameter(torch.randn(13, width) * .018)
        else:
            hidden = self.frame_hidden
            self.frame_lstm = nn.LSTM(width, hidden)
            self.memory_token = nn.Linear(hidden, width)
            self.memory_norm = nn.LayerNorm(hidden)
            self.memory_readouts = nn.Linear(hidden, 3 * width)
            with torch.no_grad():
                self.frame_lstm.bias_ih_l0[hidden:2 * hidden].fill_(1.5)
                self.frame_lstm.bias_hh_l0[hidden:2 * hidden].zero_()
            self.roles = nn.Parameter(torch.randn(5, width) * .018)
        self.region_grid = nn.Linear(width, 24)
        self.unit_grid = nn.Linear(width, 24)
        self.fusion = nn.Sequential(nn.Conv2d(104, 64, 1), nn.GroupNorm(8, 64), nn.SiLU())
        self.spatial = nn.ModuleList(
            nn.Sequential(nn.Conv2d(64, 64, 3, padding=d, dilation=d, groups=64),
                          nn.GroupNorm(8, 64), nn.Conv2d(64, 96, 1), nn.SiLU(), nn.Conv2d(96, 64, 1))
            for d in (1, 2, 4, 8))
        self.place_grid = nn.Conv2d(64, 40, 1)
        self.place_slot = nn.Linear(width, 56)
        self.policy_grid = nn.Linear(128, width)
        self.slot = nn.Sequential(nn.Linear(width + 128 + 3, width), nn.SiLU(), nn.Linear(width, 1))
        self.wait = nn.Sequential(nn.Linear(3 * width + 128 + 2, width), nn.SiLU(), nn.Linear(width, 1))
        for readout in (self.wait[-1], self.slot[-1]):
            nn.init.zeros_(readout.weight)
            nn.init.zeros_(readout.bias)
        with torch.no_grad():
            self.place_slot.weight.mul_(.05)
            self.place_slot.bias.zero_()
            for block in self.spatial:
                block[-1].weight.mul_(1 / math.sqrt(2 * len(self.spatial)))
                block[-1].bias.zero_()
        if self.auxiliary:
            self.resource = nn.Linear(width, 2 if self.enemy_elixir_input else 3)
            self.card_key = nn.Linear(emb, 32, bias=False)
            self.card_query = nn.Linear(width, 6 * 32)
            self.revealed_cycle = nn.Linear(width, 5)
            self.future_lanes = nn.Linear(width, len(AUX_HORIZONS) * 7)
            self.future_spatial = nn.Conv2d(64, 6, 1)
            self.value_aux = nn.Linear(width, 1)
            self.future_entity = nn.Linear(width, 4)
            nn.init.zeros_(self.value_aux.weight)
            nn.init.zeros_(self.value_aux.bias)
        # Retain the encoder stem's format, including its fused AdamW state.
        # The spatial GroupNorm blocks are faster with contiguous NCHW convolutions.
        self.spatial_nchw = spatial_layout() == "nchw"
        if self.spatial_nchw:
            nn.utils.convert_conv2d_weight_memory_format(self.encoder.stem, torch.channels_last)
            nn.utils.convert_conv2d_weight_memory_format(self.fusion, torch.channels_last)
        else:
            nn.utils.convert_conv2d_weight_memory_format(self, torch.channels_last)

    def prepare_inputs(self, z):
        return self.encoder.prepare_inputs(z)

    def encode_events(self, z, tick):
        e = z["events"][:, 0].float()
        count = z["count"][:, 0].long()
        order = torch.arange(e.shape[1], device=e.device)
        valid = order < count[:, None]
        flag = ((e[..., 4, None].long() >> self.encoder.event_bits) & 1).bool()
        xy = (2 * e[..., 2:4] / self.encoder.board_units - 1).masked_fill(~flag[..., 1, None], 0)
        played = e[..., 1]
        age = (tick[:, None] - played).clamp_min(0)
        interval = F.pad(played.diff(dim=1).clamp(0, 620), (1, 0)).masked_fill(~valid, 0)
        data = torch.cat((xy, (age / 6200)[..., None], (played / 6200)[..., None],
                          (e[..., 5].clamp_min(0) / 6200)[..., None], e[..., 6:7] / 8,
                          e[..., 7:8], flag, (interval / 620)[..., None]), -1)
        latent = self.event(torch.cat((self.encoder.embed(e[..., 0].long()), data), -1))
        if self.event_lstm is not None:
            with torch.autocast(e.device.type, enabled=False):
                sequence, _ = self.event_lstm(latent.float())
            summary = sequence[torch.arange(len(e), device=e.device), (count - 1).clamp_min(0)]
        else:
            summary = latent.masked_fill(~valid[..., None], 0).sum(1) / count.clamp_min(1)[:, None]
        summary = self.history_norm(summary).masked_fill(count[:, None] == 0, 0)
        recent = (count[:, None] - 8 + order[:8]).clamp_min(0)
        recent_valid = count[:, None] - 8 + order[:8] >= 0
        rows = torch.arange(len(e), device=e.device)[:, None]
        recent_xy = xy[rows, recent].masked_fill(~recent_valid[..., None], 0)
        return summary.to(latent.dtype), latent[rows, recent], recent_valid, recent_xy

    def placement(self, board, slots):
        linear, nonlinear = self.place_grid(board).flatten(2).split((32, 8), 1)
        query, scale, bias, direction = self.place_slot(slots).split((32, 8, 8, 8), -1)
        response = F.silu(torch.addcmul(bias[:, :, None], nonlinear.transpose(1, 2)[:, None], 1 + scale[:, :, None]))
        return (query @ linear).float() / math.sqrt(32) + (response @ direction[..., None]).squeeze(-1).float() / math.sqrt(8)

    def encode_observation(self, z):
        sc = z["scalars"].float()
        board, spatial, visibility, xy, unit_segments = self.encoder.encode_board(z, sc[:, 9:15])
        own = self.own(torch.cat((self.encoder.embed(z["own_deck"].long()), z["own_deck_state"].float()), -1))
        ids = z["enemy_revealed"].long()
        ranks = ((z["enemy_recent"][..., None] >> self.encoder.bits[:4]) & 1).float()
        seen = self.enemy(torch.cat((self.encoder.embed(ids), z["enemy_gap"][..., None].float() / 4, ranks), -1))
        state = self.state(sc)
        if self.frame_hidden is not None:
            context = torch.cat((own + self.roles[0], seen + self.roles[1], state[:, None] + self.roles[2:4]), 1)
            coords = F.pad(xy, (0, 0, 0, 19))
            visible = torch.cat((F.pad(visibility, (0, 8), value=True), F.pad(ids > 0, (0, 3), value=True)), 1)
            return board, unit_segments, torch.cat((spatial, context), 1), visible, coords
        summary, recent, event_valid, event_xy = self.encode_events(z, z["tick"].float())
        context = torch.cat((own + self.roles[0], seen + self.roles[1],
                             recent + self.roles[2:10], summary[:, None] + self.roles[10],
                             state[:, None] + self.roles[11:]), 1)
        coords = torch.cat((xy, xy.new_zeros(len(sc), 16, 2), event_xy, xy.new_zeros(len(sc), 3, 2)), 1)
        visible = torch.cat((F.pad(visibility, (0, 8), value=True), ids > 0, F.pad(event_valid, (0, 3), value=True)), 1)
        return board, unit_segments, torch.cat((spatial, context), 1), visible, coords

    def attend_frame(self, tokens, visible, coords, state):
        memory = self.memory_token(state[:, 0]) + self.roles[4]
        tokens = self.encoder.attend(torch.cat((tokens, memory[:, None]), 1), visible, coords)
        with torch.autocast(tokens.device.type, enabled=False):
            _, (h, c) = self.frame_lstm(tokens[:, -1].float()[None],
                                        (state[:, 0].contiguous()[None], state[:, 1].contiguous()[None]))
        return tokens[:, :-1], torch.stack((h[0], c[0]), 1)

    def advance_frame(self, z, state):
        _, _, tokens, visible, coords = self.encode_observation(z)
        return self.attend_frame(tokens, visible, coords, state)[1]

    def forward(self, z, with_aux=False, with_shape=False, with_command_features=False, *,
                with_value=True, frame_state=None):
        board, segments, tokens, visible, coords = self.encode_observation(z)
        if self.frame_hidden is not None:
            if frame_state is None:
                raise ValueError("frame_lstm requires an explicit seat state")
            tokens, state = self.attend_frame(tokens, visible, coords, frame_state)
            return (self.readout(z, board, segments, tokens, with_aux, with_shape, with_command_features,
                                 with_value, state[:, 0]), state)
        tokens = self.encoder.attend(tokens, visible, coords)
        return self.readout(z, board, segments, tokens, with_aux, with_shape, with_command_features, with_value)

    def forward_chunk(self, z, state, live, *, with_aux=False, with_command_features=False, state_only=False):
        """Run time-major chunk attention, batching the frame-local encoder and decoder."""
        steps, batch = live.shape
        flat = {key: field.flatten(0, 1) for key, field in z.items()}
        board, segments, tokens, visible, coords = self.encode_observation(flat)
        codes, states = [], []
        for tokens_t, visible_t, coords_t, live_t in zip(
                tokens.unflatten(0, (steps, batch)), visible.unflatten(0, (steps, batch)),
                coords.unflatten(0, (steps, batch)), live, strict=True):
            code, next_state = self.attend_frame(tokens_t, visible_t, coords_t, state)
            state = torch.where(live_t[:, None, None], next_state, state)
            codes.append(code)
            states.append(state)
        states = torch.stack(states)
        if state_only:
            return None, states
        out = self.readout(flat, board, segments, torch.cat(codes), with_aux, True,
                           with_command_features, with_aux, states[:, :, 0].flatten(0, 1))
        return out, states

    def readout(self, z, board, unit_segments, tokens, with_aux, with_shape, with_command_features,
                with_value, memory=None):
        batch = len(board)
        history = 9 if memory is None else 0
        units_count = min(z["ent"].shape[1], MAX_ENTITY_TOKENS)
        entity, region, own, seen, _history, policy, aux = tokens.split((units_count, 36, 8, 8, history, 1, 1), 1)
        if memory is not None:
            policy_memory, slot_memory, aux_memory = self.memory_readouts(self.memory_norm(memory)).chunk(3, -1)
            policy = policy + policy_memory[:, None]
            own = own + slot_memory[:, None]
            aux = aux + aux_memory[:, None]
        region = F.interpolate(self.region_grid(region).transpose(1, 2).reshape(batch, 24, 6, 6),
                               size=BOARD, mode="bilinear", align_corners=False)
        sums, maxima = self.encoder.reduce_cells(self.unit_grid(entity).relu(), *unit_segments, peak=True)
        units = torch.cat((sums, maxima), -1).transpose(1, 2).reshape(batch, 48, *BOARD)
        if self.spatial_nchw:
            region = region.to(board.dtype)
        board = self.fusion(torch.cat((board, region, units.to(board.dtype)), 1))
        for layer in self.spatial:
            board = board + layer(board)
        hand = z["hand_to_deck"].long()
        present = hand >= 0
        slots = own.gather(1, hand.clamp_min(0)[..., None].expand(-1, -1, self.width))
        slots = slots.masked_fill(~present[..., None], 0)
        mask = ((z["mask"][..., None] >> self.encoder.bits) & 1).bool().reshape(batch, 4, CELLS)
        mask = mask & present[..., None]
        pos, energy = masked_spatial_statistics(self.placement(board, slots), mask)
        legal = mask.any(-1)
        n = legal.sum(-1, keepdim=True)
        weights = pos.detach().exp().masked_fill(~mask, 0)
        uniform = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
        flat = board.flatten(2)
        evidence = torch.cat((torch.cat((weights, uniform), 1) @ flat.transpose(1, 2)).chunk(2, 1), -1)
        slot = self.slot(torch.cat((slots, evidence, energy.detach()), -1)).squeeze(-1).float()
        conditional, timing = masked_spatial_statistics(slot, legal)
        weighted_evidence = (conditional.exp().masked_fill(~legal, 0)[..., None] * evidence).sum(1)
        slot_mean = (slots * legal[..., None]).sum(1) / n.clamp_min(1)
        slot_max = slots.masked_fill(~legal[..., None], -torch.inf).amax(1).masked_fill(n == 0, 0)
        policy = policy[:, 0] + self.policy_grid(pooling(flat, -1))
        wait = self.wait(torch.cat((policy, slot_mean, slot_max, weighted_evidence, timing[..., :2]), -1)).float()
        cmd = command_logs(wait, slot, legal, n, self.wait_reference, self.slot_floor)
        aux = aux[:, 0]
        value = self.value_aux(aux).squeeze(-1).float() if (with_aux and self.auxiliary
                                                           or with_value and self.value_distilled) else None
        outputs = cmd, pos, value, mask
        if with_aux and self.auxiliary:
            keys = self.card_key(self.encoder.embed(self.candidate_ids))
            query = self.card_query(aux).reshape(len(aux), 6, 32)
            cards = (query @ keys.T).transpose(1, 2).float() / math.sqrt(32)
            outputs = (*outputs, V5Auxiliary(
                self.resource(aux).float(), cards, self.revealed_cycle(seen).float(),
                self.future_lanes(aux).reshape(len(aux), len(AUX_HORIZONS), 7).float(),
                self.future_spatial(board).flatten(2).float(), value, self.future_entity(entity).float()))
        if with_shape:
            outputs = (*outputs, None)
        if with_command_features:
            outputs = (*outputs, torch.cat((policy[:, None], slots), 1))
        return outputs
