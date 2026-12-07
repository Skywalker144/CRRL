"""Entity attention, patch attention and convolutional CR policies."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...core.action_space import logsumexp, masked_logs
from .battle import AUX_HORIZONS, MAX_ENTITY_TOKENS, Block, PublicFeatures, command_logs

BOARD = (32, 18)
CELLS = math.prod(BOARD)
PATCHES = (16, 9)
CONTEXT_TOKENS = 16
ENTITY_CHANNELS = 16
HISTORY_WIDTH = 32
HISTORY_GROUPS = 4
RECENT_EVENTS = 10
PLACEMENT_WIDTH = 32


def conv3(inputs, outputs, stride=1):
    return nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1)


def film(x, params):
    scale, bias = params[:, :, None, None].chunk(2, dim=1)
    return torch.addcmul(bias, x, 1 + scale)


def bounded_film(x, params):
    scale, bias = params[:, :, None, None].chunk(2, dim=1)
    return torch.addcmul(0.5 * bias.tanh(), x, 1 + 0.5 * scale.tanh())


def pooling(x, dim):
    return torch.cat((x.mean(dim), x.amax(dim)), dim=-1)


def area_logmeanexp(logits, mask):
    count = mask.sum(-1)
    total = logsumexp(logits.float().masked_fill(~mask, -torch.inf), -1)
    return total.masked_fill(count == 0, 0.0) - count.clamp_min(1).float().log()


class Rotary2D(nn.Module):
    def __init__(self, heads, head_width):
        super().__init__()
        shape = (heads, head_width // 2, 2)
        magnitude = torch.empty(shape).uniform_(-math.log(50), 0).exp()
        sign = torch.randint(0, 2, shape) * 2 - 1
        self.frequency = nn.Parameter(magnitude * sign)

    def forward(self, xy, dtype):
        # Angles use FP32 tile coordinates. Zero coordinates leave registers unrotated.
        x, y = xy[:, None, :, :, None].unbind(3)
        fx, fy = self.frequency[:, None].unbind(-1)
        angle = x * fx + y * fy
        return angle.cos().to(dtype), angle.sin().to(dtype)


class AttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        hidden = round(width * (8 / 3) / 16) * 16
        self.attn_norm = nn.RMSNorm(width, eps=1e-6)
        self.ff_norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = nn.RMSNorm(self.head_width, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_width, eps=1e-6)
        self.attn_out = nn.Linear(width, width, bias=False)
        self.gates = nn.Linear(width, 2 * hidden, bias=False)
        self.ff_out = nn.Linear(hidden, width, bias=False)

    @staticmethod
    def rotate(x, cos, sin):
        real, imag = x.chunk(2, dim=-1)
        return torch.cat((real * cos - imag * sin, imag * cos + real * sin), dim=-1)

    def forward(self, x, cos, sin, mask):
        batch, tokens, width = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(
            batch, tokens, 3, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4).unbind()
        q = self.rotate(self.q_norm(q).to(q.dtype), cos, sin)
        k = self.rotate(self.k_norm(k).to(k.dtype), cos, sin)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.attn_out(att.transpose(1, 2).reshape(batch, tokens, width))
        value, gate = self.gates(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.ff_out(value * F.silu(gate))


class NestedBottleneck(nn.Module):
    def __init__(self, channels, inner, *, global_pool=False):
        super().__init__()
        self.reduce = nn.Conv2d(channels, inner, 1)
        self.inner = nn.Sequential(conv3(inner, inner), nn.SiLU(), conv3(inner, inner))
        self.expand = nn.Conv2d(inner, channels, 1)
        self.pool = nn.Linear(2 * inner, inner) if global_pool else None

    def forward(self, x):
        y = F.silu(self.reduce(x))
        y = y + self.inner(y)
        if self.pool is not None:
            bias = self.pool(pooling(y.flatten(2), -1))
            y = y + bias[:, :, None, None]
        return x + self.expand(F.silu(y))


class ModernPolicy(PublicFeatures, nn.Module):
    def __init__(self, vocab, scalars, width, static_dim, channels, *,
                 game_prior=False, auxiliary=True, wait_reference=0.93,
                 placement_width=PLACEMENT_WIDTH, area_coupling=1.0,
                 bounded_placement=False, place_norm=False):
        super().__init__()
        self.width, self.auxiliary = width, auxiliary
        self.game_prior = game_prior
        self.wait_reference = wait_reference if game_prior else None
        self.placement_width = placement_width
        self.area_coupling = area_coupling
        self.bounded_placement = bounded_placement
        self.register_buffer("slot_floor", torch.tensor(0.01 if game_prior else 0.0))
        self.register_buffer("card_static", torch.zeros(vocab + 1, static_dim))
        self.register_buffer("entity_static", torch.zeros(vocab + 1, static_dim))
        self.register_buffer("flag_bits", torch.arange(16))
        self.register_buffer("bits", torch.arange(8, dtype=torch.uint8))
        self.register_entity_scale()
        y, x = torch.meshgrid(torch.linspace(-1, 1, BOARD[0]), torch.linspace(-1, 1, BOARD[1]), indexing="ij")
        self.register_buffer("coords", torch.stack((x, y)))

        emb = 24 + static_dim
        self.word = nn.Embedding(vocab + 1, 24, padding_idx=0)
        self.entity_encoder = nn.Sequential(
            nn.Linear(emb + 36, 32), nn.SiLU(), nn.Linear(32, ENTITY_CHANNELS), nn.ReLU()
        )
        self.hand = nn.Linear(emb + 3, width)
        self.cards = nn.Linear(emb, width)
        self.meta = nn.Linear(scalars - 8, width)
        self.register_role = nn.Parameter(torch.randn(CONTEXT_TOKENS - 3, width) * 0.018)
        self.event = nn.Sequential(
            nn.Linear(emb + 9, HISTORY_WIDTH), nn.SiLU(), nn.Linear(HISTORY_WIDTH, HISTORY_WIDTH)
        )
        self.history_groups = nn.Linear(2 * HISTORY_GROUPS * HISTORY_WIDTH, width)
        self.history_recent = nn.Linear(RECENT_EVENTS * HISTORY_WIDTH, width)

        self.place_grid = nn.Conv2d(channels, placement_width, 1)
        self.place_norm = nn.RMSNorm(placement_width, eps=1e-6) if place_norm else None
        self.place_slot = nn.Linear(width, 3 * placement_width)
        self.slot_command = nn.Linear(width, 1)
        self.command = nn.Linear(3 * width, 1)
        self.value = nn.Linear(width, 1)
        self.shape_value = nn.Linear(width, 1)
        for layer in (self.slot_command, self.command, self.value, self.shape_value):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            if bounded_placement:
                self.place_slot.weight[:2 * placement_width].zero_()
            self.place_slot.weight[-placement_width:].mul_(0.1)
        nn.init.zeros_(self.place_slot.bias)
        if auxiliary:
            self.resource_diff = nn.Linear(width, 3)
            self.enemy_cycle = nn.Linear(width, 8 * 5)
            self.future_lanes = nn.Linear(width, len(AUX_HORIZONS) * 5)
            self.future_spatial = nn.Conv2d(channels, 6, 1)

    def encode_history(self, events, count, tick):
        batch, _, n, _ = events.shape
        idx = torch.arange(n, device=events.device)
        valid = idx < count[..., None]
        z = events.float()
        age = tick[:, None, None] - z[..., 1]
        feat = torch.stack((age / 6200, z[..., 1] / 6200, z[..., 2] / 18000,
                            z[..., 3] / 32000, z[..., 4] / 32, z[..., 5] / 6200, z[..., 6] / 8,
                            (age / 400).clamp(0, 1), (-age.clamp_min(0) / 200).exp()), dim=-1)
        x = self.event(torch.cat((self.embed(events[..., 0].long()), feat), dim=-1)).float()
        x = x.masked_fill(~valid[..., None], 0)
        group = (idx * HISTORY_GROUPS // count[..., None].clamp_min(1)).clamp_max(HISTORY_GROUPS - 1)
        sums = x.new_zeros(batch, 2, HISTORY_GROUPS, HISTORY_WIDTH).scatter_add(
            2, group[..., None].expand_as(x), x
        )
        sizes = x.new_zeros(batch, 2, HISTORY_GROUPS).scatter_add(2, group, valid.float())
        old = self.history_groups((sums / sizes.clamp_min(1)[..., None]).flatten(1))
        recent = count[..., None] - 1 - torch.arange(RECENT_EVENTS, device=events.device)
        last = x.gather(2, recent.clamp(0, n - 1)[..., None].expand(-1, -1, -1, HISTORY_WIDTH))
        last = last.masked_fill((recent < 0)[..., None], 0)
        return torch.cat((old[:, None], self.history_recent(last.flatten(2))), dim=1)

    def encode_context(self, z):
        sc = z["scalars"].float()
        cards = z["cards"][:, :5].long()
        # The public hand has distinct card IDs. Canonical reduction order keeps
        # attention and command log-softmax bitwise equivariant under slot shuffles.
        hand_ids, order = cards[:, :4].sort(dim=1)
        mask = ((z["mask"][..., None] >> self.bits) & 1).bool().reshape(len(sc), 4, CELLS)
        mask = mask.gather(1, order[..., None].expand_as(mask))
        hand_data = torch.stack((sc[:, 16:20].gather(1, order), sc[:, 20:24].gather(1, order),
                                 mask.any(-1).float()), dim=-1)
        hand = self.hand(torch.cat((self.embed(hand_ids), hand_data), dim=-1))
        next_card = self.cards(self.embed(cards[:, 4:5]))
        queue = self.cards(self.embed(torch.cat((z["own_known_queue"], z["enemy_pub_queue"]), dim=1).long()))
        history = self.encode_history(z["events"], z["count"].long(), sc[:, 0] * 6200)
        meta = self.meta(torch.cat((sc[:, :16], sc[:, 24:]), dim=-1))
        context = torch.cat((hand, next_card, queue, history, meta[:, None]), dim=1)
        roles = torch.cat((self.register_role[:1].expand(4, -1), self.register_role[1:]), dim=0)
        return context + roles.to(context.dtype), mask, order.argsort(dim=1)

    @staticmethod
    def entity_cells(entities):
        x = (entities[..., 3].long() // 1000).clamp(0, BOARD[1] - 1)
        y = (entities[..., 4].long() // 1000).clamp(0, BOARD[0] - 1)
        return y * BOARD[1] + x

    @staticmethod
    def scatter_sum_fp32(features, cells):
        index = cells[..., None].expand_as(features)
        return features.new_zeros(len(features), CELLS, features.shape[-1], dtype=torch.float32).scatter_add(
            1, index, features.float()
        )

    @classmethod
    def scatter_sum(cls, features, cells):
        # FP32 accumulation is shared by all board branches under BF16.
        return cls.scatter_sum_fp32(features, cells).to(features.dtype)

    @classmethod
    def scatter_sqrt(cls, features, cells, valid):
        counts = features.new_zeros(len(features), CELLS, 1, dtype=torch.float32).scatter_add(
            1, cells[..., None], valid.float()[..., None]
        )
        total = cls.scatter_sum_fp32(features, cells)
        scaled = (total / counts.clamp_min(1.0).sqrt()).to(features.dtype)
        return scaled, counts

    def make_grid(self, features, cells, valid, overflow, *, with_max, normalize_sum=False, with_count=False):
        local = self.entity_encoder(features).masked_fill(~valid[..., None], 0)
        if normalize_sum:
            total, counts = self.scatter_sqrt(local, cells, valid)
        else:
            total = self.scatter_sum(local, cells)
            counts = None
        parts = [total]
        if with_max:
            # Nonnegative entity features make zero the identity for empty cells.
            peak = torch.zeros_like(total).scatter_reduce(
                1, cells[..., None].expand_as(local), local, reduce="amax"
            )
            parts.append(peak)
        b = len(local)
        parts.extend((overflow.flatten(2).transpose(1, 2).to(local.dtype),
                      self.coords.flatten(1).T.to(local.dtype).expand(b, -1, -1)))
        if with_count:
            if counts is None:
                counts = local.new_zeros(b, CELLS, 1, dtype=torch.float32).scatter_add(
                    1, cells[..., None], valid.float()[..., None]
                )
            parts.append(counts.log1p().to(local.dtype))
        return torch.cat(parts, dim=-1).transpose(1, 2).reshape(b, -1, *BOARD)

    def placement(self, grid, slots):
        spatial = self.place_grid(grid).flatten(2).transpose(1, 2)
        if self.place_norm is not None:
            spatial = self.place_norm(spatial).to(spatial.dtype)
        scale, bias, direction = self.place_slot(slots).chunk(3, dim=-1)
        if self.bounded_placement:
            hidden = F.silu(torch.addcmul(0.5 * bias[:, :, None].tanh(), spatial[:, None],
                                          1 + 0.5 * scale[:, :, None].tanh()))
        else:
            hidden = F.silu(torch.addcmul(bias[:, :, None], spatial[:, None], 1 + scale[:, :, None]))
        return (hidden @ direction.unsqueeze(-1)).squeeze(-1).float() / math.sqrt(self.placement_width)

    def forward(self, z, with_aux=False, with_shape=False, with_command_features=False):
        context, mask, inverse = self.encode_context(z)
        entities = z["ent"].float()
        grid, slots, meta = self.trunk(z, entities, context)
        raw_pos = self.placement(grid, slots)
        legal = mask.any(-1)
        n = legal.sum(1, keepdim=True)
        available = legal[..., None]
        mean = (slots * available).sum(1) / n.clamp_min(1)
        peak = slots.masked_fill(~available, -torch.inf).amax(1)
        peak = torch.where(n > 0, peak, 0.0)
        wait = self.command(torch.cat((meta, mean, peak), dim=-1)).float()
        slot = self.slot_command(slots).squeeze(-1).float() + self.area_coupling * area_logmeanexp(raw_pos, mask)
        cmd = command_logs(wait, slot, legal, n, self.wait_reference, self.slot_floor)
        cmd = torch.cat((cmd[:, :1], cmd[:, 1:].gather(1, inverse)), dim=1)
        order = inverse[..., None].expand_as(mask)
        pos = masked_logs(raw_pos, mask).gather(1, order)
        outputs = (cmd, pos, self.value(meta).squeeze(-1).float(), mask.gather(1, order))
        if with_aux and self.auxiliary:
            outputs = (*outputs, (
                self.resource_diff(meta).float(),
                self.enemy_cycle(meta).reshape(len(meta), 8, 5).float(),
                self.future_lanes(meta).reshape(len(meta), len(AUX_HORIZONS), 5).float(),
                self.future_spatial(grid).flatten(2).float(),
            ))
        if with_shape:
            outputs = (*outputs, self.shape_value(meta).squeeze(-1).float())
        if with_command_features:
            slots = slots.gather(1, inverse[..., None].expand_as(slots))
            outputs = (*outputs, torch.cat((meta[:, None], slots), dim=1))
        return outputs


class AttentionPolicy(ModernPolicy):
    def __init__(self, vocab, scalars, width, layers, heads, static_dim, channels, **kwargs):
        super().__init__(vocab, scalars, width, static_dim, channels, **kwargs)
        self.rotary = Rotary2D(heads, width // heads)
        self.blocks = nn.ModuleList(AttentionBlock(width, heads) for _ in range(layers))
        self.token_norm = nn.RMSNorm(width, eps=1e-6)

    def attend(self, tokens, xy, visible=None):
        cos, sin = self.rotary(xy, tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens, cos, sin, visible)
        return self.token_norm(tokens).to(tokens.dtype)


class BattleNetV2(AttentionPolicy):
    def __init__(self, vocab, scalars, width, layers, heads, static_dim, **kwargs):
        channels = 32
        super().__init__(vocab, scalars, width, layers, heads, static_dim, channels, **kwargs)
        self.unit_token = nn.Linear(24 + static_dim + 36, width)
        self.unit_grid = nn.Linear(width, channels)
        self.stem = conv3(ENTITY_CHANNELS + 4, channels)
        self.down = nn.Sequential(conv3(channels, channels, stride=2), nn.SiLU(), conv3(channels, channels))
        self.up = conv3(channels, channels)
        self.board_film = nn.Linear(width, 2 * channels)
        nn.utils.convert_conv2d_weight_memory_format(self, torch.channels_last)

    def trunk(self, z, entities, context):
        valid = entities[..., 0] > 0
        features = self.entity_features(entities)
        cells = self.entity_cells(entities)
        grid = self.stem(self.make_grid(features, cells, valid, z["overflow"], with_max=False))
        count = entities.shape[1]
        units = (entities[..., 1] == 1) | (entities[..., 1] == 2)
        rank = (2 * (~valid).int() + (~units).int()) * count + torch.arange(count, device=entities.device)
        ids = rank.topk(min(32, count), largest=False).indices
        selected = features.gather(1, ids[..., None].expand(-1, -1, features.shape[-1]))
        unit_tokens = self.unit_token(selected)
        visible = valid.gather(1, ids)
        xy = entities[..., 3:5].gather(1, ids[..., None].expand(-1, -1, 2)) / 1000
        xy = F.pad(xy, (0, 0, 0, CONTEXT_TOKENS))
        key_mask = F.pad(visible, (0, CONTEXT_TOKENS), value=True)[:, None, None, :]
        unit_tokens, context = self.attend(torch.cat((unit_tokens, context), dim=1), xy, key_mask).split(
            (ids.shape[1], CONTEXT_TOKENS), dim=1
        )
        meta = context[:, -1]
        encoded = self.unit_grid(unit_tokens).masked_fill(~visible[..., None], 0)
        grid = grid + self.scatter_sum(encoded, cells.gather(1, ids)).transpose(1, 2).reshape_as(grid)
        skip = F.silu(film(grid, self.board_film(meta)))
        low = self.down(skip)
        board = F.silu(skip + self.up(F.interpolate(low, scale_factor=2, mode="nearest")))
        return board, context[:, :4], meta


class KataHybrid(AttentionPolicy):
    def __init__(self, vocab, scalars, width, layers, heads, static_dim, **kwargs):
        channels = 32
        super().__init__(vocab, scalars, width, layers, heads, static_dim, channels, **kwargs)
        self.stem = nn.Sequential(
            conv3(2 * ENTITY_CHANNELS + 4, channels), nn.SiLU(), conv3(channels, channels), nn.SiLU()
        )
        self.down = conv3(channels, width, stride=2)
        self.up = nn.Conv2d(width, channels, 1)
        self.output_grid = conv3(channels, channels)
        y, x = torch.meshgrid(torch.arange(PATCHES[0]), torch.arange(PATCHES[1]), indexing="ij")
        xy = 2 * torch.stack((x, y), dim=-1).flatten(0, 1).float() + 1
        self.register_buffer("patch_xy", F.pad(xy, (0, 0, 0, CONTEXT_TOKENS))[None])
        nn.utils.convert_conv2d_weight_memory_format(self, torch.channels_last)

    def trunk(self, z, entities, context):
        cells = self.entity_cells(entities)
        grid = self.make_grid(self.entity_features(entities), cells, entities[..., 0] > 0,
                              z["overflow"], with_max=True)
        skip = self.stem(grid)
        patches = self.down(skip).flatten(2).transpose(1, 2)
        patches, context = self.attend(torch.cat((patches, context), dim=1), self.patch_xy).split(
            (math.prod(PATCHES), CONTEXT_TOKENS), dim=1
        )
        low = self.up(patches.transpose(1, 2).reshape(len(grid), self.width, *PATCHES))
        board = skip + F.interpolate(low, scale_factor=2, mode="nearest")
        board = board + self.output_grid(F.silu(board))
        return board, context[:, :4], context[:, -1]


class KataNBTConv(ModernPolicy):
    def __init__(self, vocab, scalars, width, layers, heads, static_dim, **kwargs):
        channels, inner = 64, 48
        super().__init__(vocab, scalars, width, static_dim, channels, **kwargs)
        self.context = nn.Sequential(nn.Linear(14 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.slot_context = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.stem = conv3(2 * ENTITY_CHANNELS + 4, channels)
        self.board_film = nn.Linear(width, 2 * channels)
        self.high_blocks = nn.Sequential(*(NestedBottleneck(channels, inner) for _ in range(layers // 3)))
        self.down = conv3(channels, channels, stride=2)
        self.low_blocks = nn.Sequential(*(
            NestedBottleneck(channels, inner, global_pool=i % 2 == 0) for i in range(layers - layers // 3)
        ))
        self.up = nn.Conv2d(channels, channels, 1)
        self.board_meta = nn.Linear(2 * channels, width)
        nn.utils.convert_conv2d_weight_memory_format(self, torch.channels_last)

    def trunk(self, z, entities, context):
        slots = context[:, :4]
        meta = self.context(torch.cat((context[:, 4:].flatten(1), pooling(slots, 1)), dim=-1))
        cells = self.entity_cells(entities)
        local = self.make_grid(self.entity_features(entities), cells, entities[..., 0] > 0,
                               z["overflow"], with_max=True)
        skip = self.high_blocks(F.silu(film(self.stem(local), self.board_film(meta))))
        low = self.low_blocks(F.silu(self.down(skip)))
        board = F.silu(skip + F.interpolate(self.up(low), scale_factor=2, mode="nearest"))
        meta = meta + self.board_meta(pooling(low.flatten(2), -1))
        slots = slots + self.slot_context(torch.cat((slots, meta[:, None].expand_as(slots)), dim=-1))
        return board, slots, meta


class BattleNetV3(AttentionPolicy):
    def __init__(self, vocab, scalars, width, layers, heads, static_dim, **kwargs):
        channels = 64
        super().__init__(
            vocab, scalars, width, layers, heads, static_dim, channels,
            placement_width=48, area_coupling=0.25, bounded_placement=True, place_norm=True,
            **kwargs,
        )
        self.unit_token = nn.Linear(24 + static_dim + 36, width)
        self.unit_grid = nn.Linear(width, channels)
        self.stem = conv3(2 * ENTITY_CHANNELS + 5, channels)
        self.board_film = nn.Linear(width, 2 * channels)
        nn.init.zeros_(self.board_film.weight)
        nn.init.zeros_(self.board_film.bias)
        self.high_encode = NestedBottleneck(channels, 32)
        self.down = conv3(channels, channels, stride=2)
        self.low_blocks = nn.Sequential(
            NestedBottleneck(channels, 32),
            NestedBottleneck(channels, 48, global_pool=True),
        )
        self.up = nn.Conv2d(channels, channels, 1)
        self.high_decode = NestedBottleneck(channels, 32)
        attn_scale = 1.0 / math.sqrt(2 * layers)
        nbt_scale = 1.0 / math.sqrt(2 * 4)
        with torch.no_grad():
            for block in self.blocks:
                block.attn_out.weight.mul_(attn_scale)
                block.ff_out.weight.mul_(attn_scale)
            for block in (self.high_encode, *self.low_blocks, self.high_decode):
                block.expand.weight.mul_(nbt_scale)
                block.expand.bias.zero_()
        nn.utils.convert_conv2d_weight_memory_format(self, torch.channels_last)

    def trunk(self, z, entities, context):
        valid = entities[..., 0] > 0
        features = self.entity_features(entities)
        cells = self.entity_cells(entities)
        local = self.make_grid(features, cells, valid, z["overflow"],
                               with_max=True, normalize_sum=True, with_count=True)
        grid = self.stem(local)
        count = entities.shape[1]
        units = (entities[..., 1] == 1) | (entities[..., 1] == 2)
        rank = (2 * (~valid).int() + (~units).int()) * count + torch.arange(count, device=entities.device)
        ids = rank.topk(min(32, count), largest=False).indices
        selected = features.gather(1, ids[..., None].expand(-1, -1, features.shape[-1]))
        unit_tokens = self.unit_token(selected)
        visible = valid.gather(1, ids)
        xy = entities[..., 3:5].gather(1, ids[..., None].expand(-1, -1, 2)) / 1000
        xy = F.pad(xy, (0, 0, 0, CONTEXT_TOKENS))
        key_mask = F.pad(visible, (0, CONTEXT_TOKENS), value=True)[:, None, None, :]
        unit_tokens, context = self.attend(torch.cat((unit_tokens, context), dim=1), xy, key_mask).split(
            (ids.shape[1], CONTEXT_TOKENS), dim=1
        )
        meta = context[:, -1]
        encoded = self.unit_grid(unit_tokens).masked_fill(~visible[..., None], 0)
        scattered, _ = self.scatter_sqrt(encoded, cells.gather(1, ids), visible)
        grid = grid + scattered.transpose(1, 2).reshape_as(grid)
        skip = self.high_encode(F.silu(bounded_film(grid, self.board_film(meta))))
        low = self.low_blocks(F.silu(self.down(skip)))
        board = F.silu(self.high_decode(skip + F.interpolate(self.up(low), scale_factor=2, mode="nearest")))
        return board, context[:, :4], meta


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

    def __init__(self, vocab, scalars, width, layers, heads, static_dim, *,
                 game_prior=False, auxiliary=True, wait_reference=0.93):
        super().__init__()
        if scalars < 58 or (scalars - 42) % 2:
            raise ValueError("BattleNetV4 expects the public CR scalar layout")
        self.width, self.auxiliary = width, auxiliary
        self.vocab = vocab
        self.wait_reference = wait_reference if game_prior else None
        self.register_buffer("slot_floor", torch.tensor(0.01 if game_prior else 0.0))
        self.register_buffer("card_static", torch.zeros(vocab + 1, static_dim))
        self.register_buffer("entity_static", torch.zeros(vocab + 1, static_dim))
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
        self.hand = nn.Linear(emb + 3, width)
        self.cards = nn.Linear(emb, width)
        self.state = nn.Linear(scalars - 24, width)
        self.event = nn.Sequential(
            nn.Linear(emb + 14, 48), nn.SiLU(), nn.Linear(48, HISTORY_WIDTH)
        )
        self.history_recent = nn.Linear(HISTORY_WIDTH, width)
        self.history_groups = nn.Linear(2 * (HISTORY_WIDTH + 1), width)
        # Region positions and register roles. The four canonical hand tokens share a role.
        count = 36 + 1 + 1 + 7 + 1 + HISTORY_GROUPS + 2 * self.recent_events + 3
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
            self.enemy_cycle = nn.Linear(width, 8 * 5)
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
        cards = z["cards"].long()
        if cards.shape[-1] != 13:
            raise ValueError("BattleNetV4 expects four hand IDs, one next ID and eight deck IDs")
        hand_ids, order = cards[:, :4].sort(dim=1)
        mask = ((z["mask"][..., None] >> self.bits) & 1).bool().reshape(len(sc), 4, CELLS)
        mask = mask.gather(1, order[..., None].expand_as(mask))
        hand_data = torch.stack((sc[:, 16:20].gather(1, order), sc[:, 20:24].gather(1, order),
                                 mask.any(-1).float()), dim=-1)
        hand_data = hand_data.masked_fill(hand_ids[..., None] == 0, 0)
        hand = self.hand(torch.cat((self.embed(hand_ids), hand_data), dim=-1))
        next_card = self.cards(self.embed(cards[:, 4:5]))
        queue = self.cards(self.embed(torch.cat((z["own_known_queue"], z["enemy_pub_queue"]), dim=1).long()))
        deck = self.cards(self.embed(cards[:, 5:13]).mean(dim=1, keepdim=True))
        history, recent = self.encode_history(z["events"], z["count"].long(), sc[:, 0] * 6200)
        meta = self.state(torch.cat((sc[:, :16], sc[:, 40:]), dim=-1))
        context = torch.cat((hand, next_card, queue, deck, history, recent, meta[:, None].expand(-1, 3, -1)), 1)
        return context, mask, order.argsort(dim=1)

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

    def local_board(self, features, cells, sides, valid, overflow, pending):
        encoded = self.entity_encoder(features)
        grouped = (3 * cells + sides).masked_fill(~valid, 3 * CELLS)
        order, offsets = self.cell_segments(grouped, 3 * CELLS)
        sums, maxima = self.reduce_cells(encoded, order, offsets, peak=True)
        b = len(encoded)
        counts = offsets.diff(dim=1).reshape(b, CELLS, 3)[..., :2].float().log1p()
        card = (pending[..., 0] * self.vocab).round().long()
        queued = self.pending(torch.cat((self.embed(card), pending[..., 1:]), dim=-1))
        xy = (pending[..., 1:3] * self.board_shape).long().clamp_min(0)
        pending_cells = xy[..., 1].clamp_max(BOARD[0] - 1) * BOARD[1] + xy[..., 0].clamp_max(BOARD[1] - 1)
        order, offsets = self.cell_segments(pending_cells.masked_fill(card == 0, CELLS), CELLS)
        queued = self.reduce_cells(queued, order, offsets)

        grid = torch.cat((sums.reshape(b, CELLS, -1).to(encoded.dtype),
                          maxima.reshape(b, CELLS, -1).to(encoded.dtype),
                          counts.to(encoded.dtype), overflow.flatten(2).transpose(1, 2).to(encoded.dtype),
                          self.coords.flatten(1).T.expand(b, -1, -1).to(encoded.dtype),
                          queued.to(encoded.dtype)), dim=-1)
        return self.stem(grid.reshape(b, *BOARD, -1).permute(0, 3, 1, 2))

    def trunk(self, z, sc, context):
        e = z["ent"].float()
        valid = e[..., 0] > 0
        cells = ModernPolicy.entity_cells(e)
        features = self.entity_features(e)
        b, n = valid.shape
        local = self.local_board(features, cells, e[..., 2].long().clamp(0, 2), valid, z["overflow"],
                                 sc[:, 24:40].reshape(b, 4, 4))
        regions = self.region_token(F.adaptive_avg_pool2d(local, (6, 6)).flatten(2).transpose(1, 2))
        context = torch.cat((regions, context), 1)
        roles = torch.cat((self.roles[:36], self.roles[36:37].expand(4, -1), self.roles[37:]))
        context = context + roles.to(context.dtype)
        units = (e[..., 1] == 1) | (e[..., 1] == 2)
        rank = (2 * (~valid).int() + (~units).int()) * n + torch.arange(n, device=e.device)
        ids = rank.topk(min(MAX_ENTITY_TOKENS, n), largest=False).indices
        visible = valid.gather(1, ids)
        # Keep the attention layout fixed when the learner trims the packed entity suffix.
        padding = MAX_ENTITY_TOKENS - ids.shape[1]
        ids = F.pad(ids, (0, padding))
        visible = F.pad(visible, (0, padding))
        selected = features.gather(1, ids[..., None].expand(-1, -1, features.shape[-1]))
        entity = self.unit_token(selected.masked_fill(~visible[..., None], 0))
        key_mask = F.pad(visible, (0, context.shape[1]), value=True)[:, None, None, :]
        tokens = torch.cat((entity, context), dim=1)
        for block in self.blocks:
            tokens = block(tokens, key_mask)
        entity, context = self.token_norm(tokens).split((ids.shape[1], context.shape[1]), dim=1)
        region_grid = self.region_grid(context[:, :36]).transpose(1, 2).reshape(b, 24, 6, 6)
        region_grid = F.interpolate(region_grid, size=BOARD, mode="bilinear", align_corners=False)
        order, offsets = self.cell_segments(cells.gather(1, ids).masked_fill(~visible, CELLS), CELLS)
        unit_grid = self.reduce_cells(self.unit_grid(entity).relu(), order, offsets).to(local.dtype)
        coords = self.coords.flatten(1).T.to(local.dtype).expand(b, -1, -1)
        grid = torch.cat((local.flatten(2).transpose(1, 2), region_grid.flatten(2).transpose(1, 2),
                          unit_grid, coords), dim=-1)
        board = self.fusion(grid.reshape(b, *BOARD, -1).permute(0, 3, 1, 2))
        for block in self.spatial:
            board = board + block(board)
        return board, context[:, 36:40], context[:, -3:]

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

    def forward(self, z, with_aux=False, with_shape=False, with_command_features=False):
        sc = z["scalars"].float()
        context, mask, inverse = self.encode_context(z, sc)
        board, slots, meta = self.trunk(z, sc, context)
        policy, value, aux = meta.unbind(1)
        flat = board.flatten(2)
        policy_grid, value_grid = self.board_meta(pooling(flat, -1)).chunk(2, dim=-1)
        policy, value = policy + policy_grid, value + value_grid
        policy = policy + self.policy_context(policy)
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
        cmd = torch.cat((cmd[:, :1], cmd[:, 1:].gather(1, inverse)), dim=1)
        order = inverse[..., None].expand_as(mask)
        outputs = (cmd, pos.gather(1, order), self.value(value).squeeze(-1).float(), mask.gather(1, order))
        if with_aux and self.auxiliary:
            aux = aux + self.aux_context(aux)
            outputs = (*outputs, (
                self.resource_diff(aux).float(),
                self.enemy_cycle(aux).reshape(len(aux), 8, 5).float(),
                self.future_lanes(aux).reshape(len(aux), len(AUX_HORIZONS), 5).float(),
                self.future_spatial(board).flatten(2).float(),
            ))
        if with_shape:
            outputs = (*outputs, self.shape_value(value).squeeze(-1).float())
        if with_command_features:
            slots = slots.gather(1, inverse[..., None].expand_as(slots))
            outputs = (*outputs, torch.cat((policy[:, None], slots), dim=1))
        return outputs


ARCHITECTURES = {
    "battlenet_v2": BattleNetV2,
    "battlenet_v3": BattleNetV3,
    "battlenet_v4": BattleNetV4,
    "kata_hybrid": KataHybrid,
    "kata_nbt_conv": KataNBTConv,
}
