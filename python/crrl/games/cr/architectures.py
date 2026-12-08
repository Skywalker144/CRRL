"""BattleNetV4 with fixed public card sets and shared card-query supervision."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...core.action_space import masked_logs
from .arena import GAME_SCALARS
from .battle import AUX_HORIZONS, MAX_ENTITY_TOKENS, Block, PublicFeatures, command_logs

BOARD = (32, 18)
CELLS = math.prod(BOARD)
ENTITY_CHANNELS = 16
HISTORY_WIDTH = 32
HISTORY_GROUPS = 4


def conv3(inputs, outputs, stride=1):
    return nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1)


def pooling(x, dim):
    return torch.cat((x.mean(dim), x.amax(dim)), dim=-1)


class BattleNetV4Block(Block):
    def __init__(self, width, heads):
        super().__init__(width, heads)
        hidden = 2 * width
        self.ff[1] = nn.Linear(width, hidden)
        self.ff[3] = nn.Linear(hidden, width)


class BattleNetV4(PublicFeatures, nn.Module):
    """Public entity and region attention with separate value and placement readouts."""

    recent_events = 8
    linear_keys = 32
    nonlinear_keys = 8

    def __init__(self, vocab, width, layers, heads, static_dim, *,
                 candidate_ids,
                 game_prior=False, auxiliary=True, wait_reference=0.93):
        super().__init__()
        self.width, self.auxiliary = width, auxiliary
        self.wait_reference = wait_reference if game_prior else None
        self.register_buffer("slot_floor", torch.tensor(0.01 if game_prior else 0.0))
        self.register_buffer("card_static", torch.zeros(vocab + 1, static_dim), persistent=False)
        self.register_buffer("entity_static", torch.zeros(vocab + 1, static_dim), persistent=False)
        self.register_buffer("candidate_ids", torch.as_tensor(candidate_ids, dtype=torch.long), persistent=False)
        self.register_buffer("flag_bits", torch.arange(16))
        self.register_buffer("bits", torch.arange(8, dtype=torch.uint8))
        self.register_entity_scale()
        y, x = torch.meshgrid(torch.linspace(-1, 1, BOARD[0]), torch.linspace(-1, 1, BOARD[1]), indexing="ij")
        self.register_buffer("coords", torch.stack((x, y)))
        self.register_buffer("board_units", torch.tensor([18000., 32000.]), persistent=False)
        self.register_buffer("board_shape", torch.tensor([BOARD[1], BOARD[0]]), persistent=False)
        self.register_buffer("cell_offsets", torch.arange(3 * CELLS + 1), persistent=False)
        self.register_buffer("sides", torch.arange(2), persistent=False)
        self.register_buffer("kinds", torch.arange(1, 5), persistent=False)
        self.register_buffer("event_flags", torch.arange(4), persistent=False)
        self.register_buffer("history_bins", torch.arange(HISTORY_GROUPS), persistent=False)
        self.register_buffer("recent_offsets", torch.arange(self.recent_events), persistent=False)
        self.register_buffer("frequencies", math.pi * torch.tensor([2., 8.]), persistent=False)

        emb = 24 + static_dim
        entity_dim = emb + 36 + 19
        channels, spatial_hidden = 32, 48
        self.word = nn.Embedding(vocab + 1, 24, padding_idx=0)
        self.entity_encoder = nn.Sequential(
            nn.Linear(entity_dim, 32), nn.SiLU(), nn.Linear(32, ENTITY_CHANNELS), nn.ReLU()
        )
        self.unit_token = nn.Sequential(nn.Linear(entity_dim, 160), nn.SiLU(), nn.Linear(160, width))
        self.pending = nn.Linear(emb + 3, 8)
        self.own_card = nn.Linear(emb + 8, width)
        self.enemy_card = nn.Linear(emb + 5, width)
        self.state = nn.Linear(GAME_SCALARS, width)
        self.event = nn.Sequential(
            nn.Linear(emb + 14, 48), nn.SiLU(), nn.Linear(48, HISTORY_WIDTH)
        )
        self.history_recent = nn.Linear(HISTORY_WIDTH, width)
        self.history_groups = nn.Linear(2 * (HISTORY_WIDTH + 1), width)
        # Card tokens share one role per side. Region and history positions have their own roles.
        count = 36 + 2 + HISTORY_GROUPS + 2 * self.recent_events + 3
        self.roles = nn.Parameter(torch.randn(count, width) * 0.018)

        self.stem = nn.Sequential(
            nn.Conv2d(6 * ENTITY_CHANNELS + 14, 32, 1), nn.SiLU(), conv3(32, 32), nn.SiLU()
        )
        self.region_token = nn.Linear(32, width)
        self.blocks = nn.ModuleList(BattleNetV4Block(width, heads) for _ in range(layers))
        self.token_norm = nn.LayerNorm(width)
        self.region_grid = nn.Linear(width, 24)
        self.unit_grid = nn.Linear(width, 24)
        self.fusion = nn.Sequential(nn.Conv2d(82, channels, 1), nn.GroupNorm(8, channels), nn.SiLU())
        self.spatial = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels),
                nn.GroupNorm(8, channels), nn.Conv2d(channels, spatial_hidden, 1), nn.SiLU(),
                nn.Conv2d(spatial_hidden, channels, 1)
            )
            for dilation in (1, 2, 4, 8)
        )

        c, r = self.linear_keys, self.nonlinear_keys
        self.place_grid = nn.Conv2d(channels, c + r, 1)
        self.place_slot = nn.Linear(width, c + 3 * r)
        self.board_meta = nn.Linear(2 * channels, 2 * width)
        self.policy_context = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width))
        value_hidden = 13 * width // 4
        self.value_context = nn.Sequential(nn.Linear(width, value_hidden), nn.GELU(), nn.Linear(value_hidden, width))
        self.command = nn.Linear(3 * width, 1)
        self.slot_command = nn.Linear(width, 1)
        self.board_command = nn.Linear(2 * channels, 1)
        self.board_slot = nn.Linear(2 * channels, 1)
        self.value = nn.Linear(width, 1)
        self.shape_value = nn.Linear(width, 1)
        for readout in (self.command, self.slot_command, self.board_command, self.board_slot,
                        self.value, self.shape_value):
            nn.init.zeros_(readout.weight)
            nn.init.zeros_(readout.bias)
        with torch.no_grad():
            self.place_slot.weight[:c].mul_(0.05)
            self.place_slot.weight[c:-r].zero_()
            self.place_slot.weight[-r:].mul_(0.05)
            for readout in (self.policy_context, self.value_context):
                readout[-1].weight.mul_(0.25)
                readout[-1].bias.zero_()
            for block in self.spatial:
                block[-1].weight.mul_(1 / math.sqrt(2 * len(self.spatial)))
                block[-1].bias.zero_()
        nn.init.zeros_(self.place_slot.bias)
        if auxiliary:
            self.aux_context = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            with torch.no_grad():
                self.aux_context[-1].weight.mul_(0.25)
                self.aux_context[-1].bias.zero_()
            self.resource_diff = nn.Linear(width, 3)
            self.card_key = nn.Linear(emb, 32, bias=False)
            self.card_query = nn.Linear(width, 6 * 32)
            self.future_lanes = nn.Linear(width, len(AUX_HORIZONS) * 5)
            self.future_spatial = nn.Conv2d(channels, 6, 1)
        nn.utils.convert_conv2d_weight_memory_format(self, torch.channels_last)

    def encode_history(self, events, count, tick):
        n = events.shape[2]
        idx = torch.arange(n, device=events.device)
        z = events.float()
        card, played, x, y, flags, revealed, kind = z.unbind(-1)
        shown = ((flags.long()[..., None] >> self.event_flags) & 1).bool()
        point_known = shown[..., 1]
        age = (tick[:, None, None] - played).clamp_min(0)
        previous = F.pad(played[..., :-1], (1, 0))
        interval = (played - previous).clamp(0, 620).masked_fill(idx == 0, 0)
        feat = torch.stack((age / 6200, played / 6200,
                            (x / 18000).masked_fill(~point_known, 0),
                            (y / 32000).masked_fill(~point_known, 0),
                            revealed.clamp_min(0) / 6200, kind / 8,
                            (age / 400).clamp_max(1), (-age / 200).exp(),
                            ((revealed - played).clamp_min(0) / 620).masked_fill(~point_known, 0),
                            interval / 620), dim=-1)
        event = self.event(torch.cat((self.embed(card.long()), feat, shown.float()), dim=-1))
        valid = idx < count[..., None]
        bins = (played.long() // 1550).clamp(0, HISTORY_GROUPS - 1)
        bucket = (bins[..., None] == self.history_bins) & valid[..., None]
        sizes = bucket.sum(dim=2)
        with torch.autocast(device_type=z.device.type, enabled=False):
            sums = bucket.transpose(-1, -2).float() @ event.float()
        summary = torch.cat((sums / sizes.clamp_min(1)[..., None], sizes.float().log1p()[..., None]), dim=-1)
        history = self.history_groups(summary.transpose(1, 2).flatten(2))
        recent = count[..., None] - 1 - self.recent_offsets
        last = event.gather(2, recent.clamp(0, n - 1)[..., None].expand(-1, -1, -1, HISTORY_WIDTH))
        return history, self.history_recent(last.masked_fill((recent < 0)[..., None], 0).flatten(1, 2))

    def encode_context(self, z, sc):
        own_ids = z["own_deck"].long()
        enemy_ids = z["enemy_revealed"].long()
        own = self.own_card(torch.cat((self.embed(own_ids), z["own_deck_state"].float()), dim=-1))
        shown_order = ((z["enemy_recent"][..., None] >> self.bits[:4]) & 1).float()
        enemy_data = torch.cat((z["enemy_gap"].float()[..., None] / 4, shown_order), dim=-1)
        enemy = self.enemy_card(torch.cat((self.embed(enemy_ids), enemy_data), dim=-1))
        history, recent = self.encode_history(z["events"], z["count"].long(), sc[:, 0] * 6200)
        meta = self.state(sc)
        context = torch.cat((own, enemy, history, recent, meta[:, None].expand(-1, 3, -1)), dim=1)
        return context, enemy_ids != 0

    def entity_features(self, e):
        xy, target = e[..., 3:5], e[..., 11:13]
        has_target = (e[..., 0] > 0) & (target != 0).any(-1)
        has_aim = (e[..., 1] == 3) & (e[..., 16] >= 0)
        source = torch.cat((e[..., :11], target.masked_fill(~has_target[..., None], 0),
                            e[..., 13:16], e[..., 16:18].masked_fill(~has_aim[..., None], 0), e[..., 18:]), -1)
        relative = ((target - xy) / self.board_units).masked_fill(~has_target[..., None], 0)
        tile = xy / 1000
        offset = (tile - tile.floor()) - 0.5
        angles = (xy / self.board_units)[..., None] * self.frequencies
        position = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        return torch.cat((super().entity_features(source), (e[..., 1, None] == self.kinds).float(),
                          (e[..., 2, None] == self.sides).float(), has_target[..., None].float(),
                          relative, offset, position), dim=-1)

    def cell_segments(self, cells, size):
        # The sentinel lies beyond the last segment. Fixed offsets avoid dynamic output shapes,
        # and stable ordering makes the FP32 sums repeatable even with same-cell collisions.
        order = cells.argsort(dim=1, stable=True)
        offsets = torch.searchsorted(cells.gather(1, order),
                                    self.cell_offsets[:size + 1].expand(len(cells), -1).contiguous())
        return order, offsets

    @staticmethod
    def reduce_cells(features, order, offsets, *, peak=False):
        values = features.gather(1, order[..., None].expand_as(features)).float()
        sums = torch.segment_reduce(values, "sum", offsets=offsets, axis=1, unsafe=True, initial=0.)
        if peak:
            maxima = torch.segment_reduce(values, "max", offsets=offsets, axis=1, unsafe=True, initial=0.)
            return sums, maxima
        return sums

    def board_layout(self, z, e):
        valid = e[..., 0] > 0
        xy = (e[..., 3:5] / 1000).long()
        cells = xy[..., 1].clamp(0, BOARD[0] - 1) * BOARD[1] + xy[..., 0].clamp(0, BOARD[1] - 1)
        sides = e[..., 2].long().clamp(0, 2)
        grouped = (3 * cells + sides).masked_fill(~valid, 3 * CELLS)
        xy = (z["pending_state"][..., :2] * self.board_shape).long().clamp_min(0)
        pending_cells = xy[..., 1].clamp_max(BOARD[0] - 1) * BOARD[1] + xy[..., 0].clamp_max(BOARD[1] - 1)
        n = valid.shape[1]
        units = (e[..., 1] == 1) | (e[..., 1] == 2)
        rank = (2 * (~valid).int() + (~units).int()) * n + torch.arange(n, device=e.device)
        ids = rank.topk(min(MAX_ENTITY_TOKENS, n), largest=False).indices
        visible = valid.gather(1, ids)
        # Keep the attention layout fixed when the learner trims the packed entity suffix.
        padding = MAX_ENTITY_TOKENS - ids.shape[1]
        ids = F.pad(ids, (0, padding))
        visible = F.pad(visible, (0, padding))
        return (self.cell_segments(grouped, 3 * CELLS),
                self.cell_segments(pending_cells.masked_fill(z["pending_card"] == 0, CELLS), CELLS),
                self.cell_segments(cells.gather(1, ids).masked_fill(~visible, CELLS), CELLS), ids, visible)

    def prepare_inputs(self, z):
        # The segment boundaries and token indices depend only on this minibatch.
        return {**z, "board_layout": self.board_layout(z, z["ent"].float())}

    def local_board(self, features, entity_segments, pending_segments, overflow, card, pending):
        encoded = self.entity_encoder(features)
        sums, maxima = self.reduce_cells(encoded, *entity_segments, peak=True)
        b = len(encoded)
        counts = entity_segments[1].diff(dim=1).reshape(b, CELLS, 3)[..., :2].float().log1p()
        queued = self.pending(torch.cat((self.embed(card.long()), pending.float()), dim=-1))
        queued = self.reduce_cells(queued, *pending_segments)

        grid = torch.cat((sums.reshape(b, CELLS, -1).to(encoded.dtype),
                          maxima.reshape(b, CELLS, -1).to(encoded.dtype),
                          counts.to(encoded.dtype), overflow.flatten(2).transpose(1, 2).to(encoded.dtype),
                          self.coords.flatten(1).T.expand(b, -1, -1).to(encoded.dtype),
                          queued.to(encoded.dtype)), dim=-1)
        return self.stem(grid.reshape(b, *BOARD, -1).permute(0, 3, 1, 2))

    def trunk(self, z, context, enemy_visible):
        e = z["ent"].float()
        layout = z["board_layout"] if "board_layout" in z else self.board_layout(z, e)
        entity_segments, pending_segments, unit_segments, ids, visible = layout
        features = self.entity_features(e)
        b = len(e)
        local = self.local_board(features, entity_segments, pending_segments, z["overflow"],
                                 z["pending_card"], z["pending_state"])
        regions = self.region_token(F.adaptive_avg_pool2d(local, (6, 6)).flatten(2).transpose(1, 2))
        context = torch.cat((regions, context), 1)
        roles = torch.cat((self.roles[:36], self.roles[36:37].expand(8, -1),
                           self.roles[37:38].expand(8, -1), self.roles[38:]))
        context = context + roles.to(context.dtype)
        selected = features.gather(1, ids[..., None].expand(-1, -1, features.shape[-1]))
        entity = self.unit_token(selected.masked_fill(~visible[..., None], 0))
        context_visible = F.pad(enemy_visible, (44, context.shape[1] - 52), value=True)
        key_mask = torch.cat((visible, context_visible), dim=1)[:, None, None, :]
        tokens = torch.cat((entity, context), dim=1)
        for block in self.blocks:
            tokens = block(tokens, key_mask)
        entity, context = self.token_norm(tokens).split((ids.shape[1], context.shape[1]), dim=1)
        region_grid = self.region_grid(context[:, :36]).transpose(1, 2).reshape(b, 24, 6, 6)
        region_grid = F.interpolate(region_grid, size=BOARD, mode="bilinear", align_corners=False)
        unit_grid = self.reduce_cells(self.unit_grid(entity).relu(), *unit_segments).to(local.dtype)
        coords = self.coords.flatten(1).T.to(local.dtype).expand(b, -1, -1)
        grid = torch.cat((local.flatten(2).transpose(1, 2), region_grid.flatten(2).transpose(1, 2),
                          unit_grid, coords), dim=-1)
        board = self.fusion(grid.reshape(b, *BOARD, -1).permute(0, 3, 1, 2))
        for block in self.spatial:
            board = board + block(board)
        return board, context[:, 36:44], context[:, -3:]

    def placement(self, board, slots):
        linear, nonlinear = self.place_grid(board).flatten(2).split((self.linear_keys, self.nonlinear_keys), dim=1)
        query, scale, bias, direction = self.place_slot(slots).split(
            (self.linear_keys, self.nonlinear_keys, self.nonlinear_keys, self.nonlinear_keys), dim=-1
        )
        hidden = F.silu(torch.addcmul(bias[:, :, None], nonlinear.transpose(1, 2)[:, None],
                                     1 + scale[:, :, None]))
        residual = (hidden @ direction.unsqueeze(-1)).squeeze(-1)
        return ((query @ linear).float() / math.sqrt(self.linear_keys)
                + residual.float() / math.sqrt(self.nonlinear_keys))

    def forward(self, z, with_aux=False, with_shape=False, with_command_features=False, *, with_value=True):
        sc = z["scalars"].float()
        context, enemy_visible = self.encode_context(z, sc)
        board, own, meta = self.trunk(z, context, enemy_visible)
        hand = z["hand_to_deck"].long()
        present = hand >= 0
        slots = own.gather(1, hand.clamp_min(0)[..., None].expand(-1, -1, self.width))
        slots = slots.masked_fill(~present[..., None], 0)
        mask = ((z["mask"][..., None] >> self.bits) & 1).bool().reshape(len(sc), 4, CELLS)
        mask = mask & present[..., None]
        policy, value, aux = meta.unbind(1)
        flat = board.flatten(2)
        policy_grid, value_grid = self.board_meta(pooling(flat, -1)).chunk(2, dim=-1)
        policy = policy + policy_grid
        policy = policy + self.policy_context(policy)
        if with_value or with_shape:
            value = value + value_grid
            value = value + self.value_context(value)
        pos = masked_logs(self.placement(board, slots), mask)
        legal = mask.any(-1)
        n = legal.sum(-1, keepdim=True)
        available = legal[..., None]
        mean = (slots * available).sum(dim=1) / n.clamp_min(1)
        peak = slots.masked_fill(~available, -torch.inf).amax(dim=1).masked_fill(n == 0, 0)
        # The dummy cell of an unavailable slot carries no board evidence. Command gradients
        # train the shared board through pooling, while placement logits only select weights.
        weights = pos.detach().exp().masked_fill(~mask, 0)
        uniform = mask.float() / mask.sum(-1, keepdim=True).clamp_min(1)
        pooled = torch.cat((weights, uniform), dim=1) @ flat.transpose(1, 2)
        evidence = torch.cat(pooled.chunk(2, dim=1), dim=-1)
        wait = self.command(torch.cat((policy, mean, peak), dim=-1)).float()
        wait = wait + self.board_command(evidence.sum(dim=1) / n.clamp_min(1)).float()
        slot = (self.slot_command(slots) + self.board_slot(evidence)).squeeze(-1).float()
        cmd = command_logs(wait, slot, legal, n, self.wait_reference, self.slot_floor)
        outputs = cmd, pos, self.value(value).squeeze(-1).float() if with_value else None, mask
        if with_aux and self.auxiliary:
            aux = aux + self.aux_context(aux)
            query = self.card_query(aux).reshape(len(aux), 6, 32)
            keys = self.card_key(self.embed(self.candidate_ids))
            card_logits = (query @ keys.T).transpose(1, 2).float() / math.sqrt(32)
            outputs = (*outputs, (
                self.resource_diff(aux).float(),
                card_logits,
                self.future_lanes(aux).reshape(len(aux), len(AUX_HORIZONS), 5).float(),
                self.future_spatial(board).flatten(2).float(),
            ))
        if with_shape:
            outputs = (*outputs, self.shape_value(value).squeeze(-1).float())
        if with_command_features:
            outputs = (*outputs, torch.cat((policy[:, None], slots), dim=1))
        return outputs
