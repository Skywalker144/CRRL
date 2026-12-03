"""Stateless battle policy. The same joint distribution drives collection, PPO and replay."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...core.action_space import masked_logs

AUX_HORIZONS = (20, 60, 120)


class CommandCritic(nn.Module):
    """Training-only readout over BattleNet tokens and the referee's private deal."""

    def __init__(self, vocab, width):
        super().__init__()
        self.cards = nn.Embedding(vocab + 1, 16, padding_idx=0)
        # Four hand slots and four ordered queue positions for each seat.
        self.private = nn.Linear(16 * 16 + 4 + 8, width)
        self.readout = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, tokens, obs):
        cards = self.cards(obs["deal"].long()).flatten(1)
        context = self.private(torch.cat((cards, obs["resources"], obs["field"]), -1))
        return self.readout(torch.cat((tokens.detach(), context[:, None].expand_as(tokens)), -1)).squeeze(-1).float()


class Block(nn.Module):
    def __init__(self, d, heads=6):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d)
        )

    def forward(self, x, key_mask=None):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .reshape(b, t, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        att = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
            .transpose(1, 2)
            .reshape(b, t, d)
        )
        x = x + self.out(att)
        return x + self.ff(x)


class SpatialBlock(nn.Sequential):
    def __init__(self, dilation):
        super().__init__(
            nn.Conv2d(64, 64, 3, padding=dilation, dilation=dilation, groups=64),
            nn.GroupNorm(8, 64),
            nn.Conv2d(64, 128, 1),
            nn.GELU(),
            nn.Conv2d(128, 64, 1),
        )


class BattleNet(nn.Module):
    def _initial_slot_floor(self):
        return 0.01 if self.game_prior else 0.0

    def __init__(self, vocab, scalars, width, layers, heads, static_dim, *,
                 game_prior=False, auxiliary=True, wait_reference=0.93):
        super().__init__()
        if width % heads or layers < 1:
            raise ValueError("incompatible attention shape")
        self.width = width
        self.game_prior = game_prior
        self.auxiliary = auxiliary
        self.wait_reference = wait_reference if game_prior else None
        self.register_buffer("slot_floor", torch.tensor(self._initial_slot_floor(), dtype=torch.float32))
        emb = 24 + static_dim
        self.register_buffer("card_static", torch.zeros(vocab + 1, static_dim))
        self.register_buffer("entity_static", torch.zeros(vocab + 1, static_dim))
        entity_dim = emb + 36
        self.history_groups, self.recent_events = 4, 4
        self.word = nn.Embedding(vocab + 1, 24, padding_idx=0)
        self.entity = nn.Sequential(nn.Linear(entity_dim, 32), nn.GELU(), nn.Linear(32, 24))
        self.spatial = nn.Sequential(
            nn.Conv2d(28, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU()
        )
        self.region = nn.Linear(32, width)
        self.event = nn.Sequential(nn.Linear(emb + 9, 48), nn.GELU(), nn.Linear(48, width))
        self.cards = nn.Linear(emb, width)
        self.state = nn.Linear(scalars - 8, width)
        self.pe = nn.Parameter(torch.randn(36 + 2 * (self.history_groups + self.recent_events) + 2, width) * .018)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)), nn.LayerNorm(width))
        self.command = nn.Linear(width * 3, 1)
        self.value = nn.Linear(width, 1)
        self.unit_token = nn.Linear(entity_dim, width)
        self.slot_command = nn.Linear(width, 1)
        self.hand = nn.Linear(emb + 3, width)
        self.hand_slot = nn.Parameter(torch.randn(width) * .018)
        self.context_grid = nn.Linear(width, 64)
        self.query = nn.Linear(width, 64)
        self.entity_grid = nn.Linear(width, 64)
        self.meta_grid = nn.Linear(width, 32)
        self.spatial_fusion = nn.Conv2d(32 + 64 + 64 + 32 + 2, 64, 1)
        self.spatial_projection = nn.Conv2d(64, 64, 1)
        self.shape_value = nn.Linear(width, 1)
        for layer in (self.command, self.slot_command, self.value, self.shape_value):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("flag_bits", torch.arange(16))
        self.fusion_norm = nn.GroupNorm(8, 64)
        self.spatial_residuals = nn.ModuleList(SpatialBlock(d) for d in (1, 2, 4))
        self.film = nn.Linear(width, 128)
        with torch.no_grad():
            self.query.weight.mul_(0.05)
            self.query.bias.zero_()
        self.own_cycle_position = nn.Parameter(torch.randn(3, width) * 0.018)
        self.enemy_cycle_position = nn.Parameter(torch.randn(4, width) * 0.018)
        if auxiliary:
            self.resource_diff = nn.Linear(width, 3)
            self.enemy_cycle = nn.Linear(width, 8 * 5)
            self.enemy_next_play = nn.Linear(width, 9)
            self.enemy_next_lane = nn.Linear(width, 1)
            self.future_lanes = nn.Linear(width, len(AUX_HORIZONS) * 5)
            self.future_spatial = nn.Conv2d(64, 6, 1)
        x, y = torch.meshgrid(torch.linspace(-1, 1, 18), torch.linspace(-1, 1, 32), indexing="xy")
        self.register_buffer("coords", torch.stack([x, y]))
        self.register_buffer(
            "entity_scale",
            torch.tensor(
                [
                    4,
                    2,
                    18000,
                    32000,
                    1500,
                    1500,
                    6000,
                    6000,
                    4096,
                    2000,
                    18000,
                    32000,
                    16,
                    2000,
                    2000,
                    18000,
                    32000,
                    5000,
                ]
            ).float(),
        )
        self.register_buffer("bits", torch.arange(8))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Releases predating the schedule used a fixed Python scalar.
        key = prefix + "slot_floor"
        if key not in state_dict:
            state_dict[key] = self.slot_floor.new_full((), self._initial_slot_floor())
        super()._load_from_state_dict(state_dict, prefix, *args)

    def embed(self, ids, entity=False):
        features = self.entity_static if entity else self.card_static
        return torch.cat((self.word(ids), features[ids]), -1)

    def history(self, z, count, tick):
        b, _, n, _ = z.shape
        ix = torch.arange(n, device=z.device).view(1, 1, -1)
        valid = ix < count[:, :, None]
        z = z.float()
        age = tick[:, None, None] - z[..., 1]
        recency = ((age / 400).clamp(0, 1), (-age.clamp_min(0) / 200).exp())
        feat = torch.stack(
            [
                age / 6200,
                z[..., 1] / 6200,
                z[..., 2] / 18000,
                z[..., 3] / 32000,
                z[..., 4] / 32,
                z[..., 5] / 6200,
                z[..., 6] / 8,
                *recency,
            ],
            -1,
        )
        x = self.event(torch.cat((self.embed(z[..., 0].long()), feat), -1)) * valid[..., None]
        # All events contribute to ordered blocks, including those outside the recent window.
        groups = self.history_groups
        group = (ix * groups // count.clamp_min(1)[:, :, None]).clamp_max(groups - 1)
        bucket = x.new_zeros(b, 2, groups, self.width).scatter_add_(
            2, group[..., None].expand_as(x), x
        )
        sizes = x.new_zeros(b, 2, groups).scatter_add_(2, group, valid.to(x.dtype))
        bucket = bucket / sizes.clamp_min(1)[..., None]
        recent = count[:, :, None] - 1 - torch.arange(self.recent_events, device=z.device)
        last = (
            x.gather(2, recent.clamp(0, n - 1)[..., None].expand(-1, -1, -1, self.width))
            * (recent >= 0)[..., None]
        )
        return torch.cat([bucket.flatten(1, 2), last.flatten(1, 2)], 1)

    def spatial_keys(self, local, tokens, entity_tokens, cells, visible):
        b = len(local)
        entities = self.entity_grid(entity_tokens) * visible[..., None]
        entity_map = entities.new_zeros(b, 576, 64, dtype=torch.float32).scatter_add_(
            1, cells[..., None].expand(-1, -1, 64), entities.float()
        )
        region = self.context_grid(tokens[:, :36]).transpose(1, 2).reshape(b, 64, 6, 6)
        region = F.interpolate(region, size=(32, 18), mode="bilinear", align_corners=False)
        meta = self.meta_grid(tokens[:, -1]).reshape(b, 32, 1, 1).expand(-1, -1, 32, 18)
        keys = torch.cat(
            [
                local,
                entity_map.transpose(1, 2).reshape(b, 64, 32, 18).to(local.dtype),
                region,
                meta,
                self.coords.to(local.dtype).expand(b, -1, -1, -1),
            ],
            1,
        ).contiguous(memory_format=torch.channels_last)
        keys = self.spatial_fusion(keys)
        keys = F.gelu(self.fusion_norm(keys))
        for conv in self.spatial_residuals:
            residual = conv(keys)
            keys = keys + residual
        return self.spatial_projection(keys)

    def entity_features(self, e):
        flag_value = e[..., 9].long()
        flags = (flag_value[..., None] >> self.flag_bits) & 1
        continuous = (e[..., 1:] / self.entity_scale).clamp(-4, 4)
        max_hp = e[..., 8].clamp_min(1)
        extras = tuple((e[..., i] / max_hp).clamp(0, 1)[..., None] for i in (7, 15))
        return torch.cat(
            (self.embed(e[..., 0].long(), entity=True), continuous, *extras, flags.float()), -1
        )

    def forward(self, z, with_aux=False, with_shape=False, with_command_features=False):
        e = z["ent"].float()
        b = len(e)
        valid = e[:, :, 0] > 0
        obs = self.entity_features(e)
        features = self.entity(obs) * valid[:, :, None]
        cell = (e[:, :, 4].long() // 1000).clamp(0, 31) * 18 + (e[:, :, 3].long() // 1000).clamp(
            0, 17
        )
        grid = features.new_zeros(b, 24, 576).scatter_add_(
            2, cell[:, None, :].expand(-1, 24, -1), features.transpose(1, 2)
        )
        local = self.spatial(
            torch.cat(
                [
                    grid.reshape(b, 24, 32, 18),
                    z["overflow"].float(),
                    self.coords.expand(b, -1, -1, -1),
                ],
                1,
            )
        )
        region = self.region(F.adaptive_avg_pool2d(local, (6, 6)).flatten(2).transpose(1, 2))
        cards = z["cards"][:, :5]
        c = self.embed(cards.long())
        sc = z["scalars"].float()
        h = self.history(z["events"], z["count"].long(), sc[:, 0] * 6200)
        mask = (((z["mask"].long()[:, :, None] >> self.bits) & 1) != 0).reshape(b, 4, 576)
        legal = mask.any(-1)
        hand_data = torch.stack((sc[:, 16:20], sc[:, 20:24], legal.float()), -1)
        hand = self.hand(torch.cat((c[:, :4], hand_data), -1)) + self.hand_slot
        board = torch.cat((region, h), 1) + self.pe[:-2]
        own_cycle = self.cards(self.embed(z["own_known_queue"].long()))
        enemy_cycle = self.cards(self.embed(z["enemy_pub_queue"].long()))
        board = torch.cat((board, own_cycle + self.own_cycle_position,
                           enemy_cycle + self.enemy_cycle_position), 1)
        meta = self.state(torch.cat((sc[:, :16], sc[:, 24:]), 1))
        next_card = self.cards(c[:, 4:5]) + self.pe[-2]
        context = torch.cat((board, hand, next_card, meta[:, None] + self.pe[-1]), 1)
        # Select visible troop and building tokens before transient effects.
        units = (e[:, :, 1] == 1) | (e[:, :, 1] == 2)
        rank = ((~valid).int() * 2 + (~units).int()) * e.shape[1] + torch.arange(e.shape[1], device=e.device)
        ids = rank.topk(48, largest=False).indices
        entity_tokens = self.unit_token(obs.gather(1, ids[..., None].expand(-1, -1, obs.shape[-1])))
        tokens = torch.cat((entity_tokens, context), 1)
        visible = torch.cat((valid.gather(1, ids), valid.new_ones(b, context.shape[1])), 1)[:, None, None, :]
        # Recompute the attention blocks for large learner batches. These blocks have
        # no stochastic layers or running buffers, so their recomputation consumes no RNG.
        large_batch = tokens.is_cuda and torch.is_grad_enabled() and tokens.numel() >= 2**24
        for block in self.blocks[:-1]:
            if large_batch:
                tokens = checkpoint(block, tokens, visible, use_reentrant=False, preserve_rng_state=False)
            else:
                tokens = block(tokens, visible)
        entities, tokens = self.blocks[-1](tokens).split((48, context.shape[1]), dim=1)
        keys = self.spatial_keys(local, tokens, entities, cell.gather(1, ids), valid.gather(1, ids))
        slots, meta = tokens[:, -6:-2], tokens[:, -1]
        query = self.query(slots)
        gamma, shift = self.film(slots).chunk(2, -1)
        # Contract FiLM with the query without materializing four spatial maps.
        pos = (query * (1 + gamma.tanh())) @ keys.flatten(2) + (query * shift).sum(-1, keepdim=True)
        pos = pos / math.sqrt(keys.shape[1])
        n = legal.sum(1, keepdim=True)
        available = legal[..., None]
        pooled_mean = (slots * available).sum(1) / n.clamp_min(1)
        pooled_max = slots.masked_fill(~available, -torch.inf).amax(1)
        pooled_max = torch.where(n > 0, pooled_max, 0.0)
        wait = self.command(torch.cat((meta, pooled_mean, pooled_max), 1)).float()
        slot = self.slot_command(slots).squeeze(-1).float()
        command_mask = torch.cat((torch.ones_like(n, dtype=torch.bool), legal), -1)
        if self.game_prior:
            p_wait = self.wait_reference
            raw_slot = masked_logs(slot, legal)
            slot_mass = (1 - n * self.slot_floor) * raw_slot.exp() + legal * self.slot_floor
            gate = wait + math.log(p_wait / (1 - p_wait))
            play = F.logsigmoid(-gate) + slot_mass.clamp_min(1e-30).log()
            cmd = torch.cat((F.logsigmoid(gate), play), 1)
        else:
            cmd = torch.cat((wait, slot), 1)
        cmd = masked_logs(cmd, command_mask)
        pos = masked_logs(pos, mask)
        outputs = (cmd, pos, self.value(meta).squeeze(1).float(), mask)
        if with_aux and self.auxiliary:
            outputs = (*outputs, (
                self.resource_diff(meta).float(),
                self.enemy_cycle(meta).reshape(b, 8, 5).float(),
                self.enemy_next_play(meta).float(),
                self.enemy_next_lane(meta).squeeze(1).float(),
                self.future_lanes(meta).reshape(b, len(AUX_HORIZONS), 5).float(),
                self.future_spatial(keys).flatten(2).float(),
            ))
        if with_shape:
            outputs = (*outputs, self.shape_value(meta).squeeze(1).float())
        if with_command_features:
            outputs = (*outputs, torch.cat((meta[:, None], slots), 1))
        return outputs
