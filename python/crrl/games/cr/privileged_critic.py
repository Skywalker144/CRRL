"""Independent state-value network and categorical scalar target projection."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .arena import V5_SCALARS
from .battlenet_v5 import V5Encoder


VALUE_CONTRACT = 2
SUPPORT_SIZE = 101
SHAPE_BOUND = 3.5


def two_hot(target, support):
    """Linearly interpolate within the support and project outside onto its endpoints."""
    spacing = (support[-1] - support[0]) / (len(support) - 1)
    index = ((target.float() - support[0]) / spacing).clamp(0, len(support) - 1)
    low = index.floor().long()
    high = (low + 1).clamp_max(len(support) - 1)
    fraction = index - low
    result = torch.zeros((*target.shape, len(support)), dtype=torch.float32, device=target.device)
    result.scatter_add_(-1, low[..., None], (1 - fraction)[..., None])
    result.scatter_add_(-1, high[..., None], fraction[..., None])
    return result


def paired_values(predicted):
    """Enforce seat-complementary frozen bootstraps on the physical game axis."""
    win, margin, shape = (x.reshape(*x.shape[:-1], -1, 2) for x in predicted)
    w = (win[..., 0] + 1 - win[..., 1]) * .5
    m = (margin[..., 0] - margin[..., 1]) * .5
    s = (shape[..., 0] - shape[..., 1]) * .5
    return tuple(x.reshape(original.shape).astype(np.float32) for x, original in
                 zip((np.stack((w, 1 - w), -1), np.stack((m, -m), -1), np.stack((s, -s), -1)),
                     predicted, strict=True))


class PrivilegedCritic(nn.Module):
    def __init__(self, vocab, card, entity, buffs, *, width=256, layers=4, heads=8):
        super().__init__()
        self.encoder = V5Encoder(vocab, width, layers, heads, card, entity, buffs)
        self.card = nn.Linear(self.encoder.embed_dim + 4, width)
        self.pending = nn.Linear(self.encoder.embed_dim + 3, width)
        self.state = nn.Linear(V5_SCALARS + 6, width)
        self.roles = nn.Parameter(torch.randn(16 + 2 + 3, width) * .018)
        self.shared = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
        self.win = nn.Linear(width, 1)
        self.margin = nn.Linear(width, SUPPORT_SIZE)
        self.shape = nn.Linear(width, SUPPORT_SIZE)
        self.register_buffer("margin_support", torch.linspace(-1, 1, SUPPORT_SIZE))
        self.register_buffer("shape_support", torch.linspace(-SHAPE_BOUND, SHAPE_BOUND, SUPPORT_SIZE))
        for head in (self.win, self.margin, self.shape):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.utils.convert_conv2d_weight_memory_format(self, torch.channels_last)

    def forward(self, z, public):
        scalars = public["scalars"][..., :V5_SCALARS].float()
        _, board, valid, xy, _ = self.encoder.encode_board(z, scalars[:, 9:15], decode_units=False)
        card_id = z["cards"].long()
        cards = self.card(torch.cat((self.encoder.embed(card_id), z["card_state"].float()), -1))
        pending_id = z["pending_card"].long()
        pending = self.pending(torch.cat((self.encoder.embed(pending_id), z["pending_state"].float()), -1))
        visible = public["ent"][..., -1] != 0
        public_features = self.encoder.entity_features(public["ent"], public["timers"])
        public_mean = (public_features * visible[..., None]).sum(1) / visible.sum(1, keepdim=True).clamp_min(1)
        public_token = self.encoder.unit_token(public_mean)
        state = self.state(torch.cat((scalars, z["resources"].float()), -1))
        cards = cards + self.roles[:16]
        pending = pending + self.roles[16:18].repeat_interleave(pending.shape[1] // 2, 0)
        context = torch.cat((cards, pending, public_token[:, None] + self.roles[18],
                             state[:, None] + self.roles[19:]), 1)
        pending_xy = (2 * z["pending_state"][..., :2].float() - 1).masked_fill(pending_id[..., None] == 0, 0)
        coords = torch.cat((xy, xy.new_zeros(len(xy), 16, 2), pending_xy, xy.new_zeros(len(xy), 3, 2)), 1)
        valid = torch.cat((valid, card_id > 0, F.pad(pending_id > 0, (0, 3), value=True)), 1)
        tokens = self.encoder.attend(torch.cat((board, context), 1), valid, coords)[:, -2:]
        features = tokens + self.shared(tokens)
        return (
            self.win(features[:, 0]).squeeze(-1).float(),
            self.margin(features[:, 1]).float(),
            self.shape(features[:, 1]).float(),
        )

    def expected(self, logits):
        win, margin, shape = logits
        return win.sigmoid(), margin.softmax(-1) @ self.margin_support, shape.softmax(-1) @ self.shape_support

    def losses(self, logits, win, margin, shape):
        main = F.binary_cross_entropy_with_logits(logits[0], win)
        margin_ce = F.cross_entropy(logits[1], two_hot(margin, self.margin_support))
        shape_ce = F.cross_entropy(logits[2], two_hot(shape, self.shape_support))
        return main, margin_ce, shape_ce
