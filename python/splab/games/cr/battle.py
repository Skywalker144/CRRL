"""Stateless battle policy. The same joint distribution drives collection, PPO and replay."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...core.action_space import masked_logs

AUX_HORIZONS = (20, 60, 120)
MAX_ENTITY_TOKENS = 48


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


def command_logs(wait, slot, legal, n, wait_reference, slot_floor):
    command_mask = torch.cat((torch.ones_like(n, dtype=torch.bool), legal), -1)
    if wait_reference is not None:
        p_wait = wait_reference
        raw_slot = masked_logs(slot, legal).masked_fill(~legal, 0.0)
        # Preserve the slot KL gradient at tiny legal probabilities when the floor reaches zero.
        log_slot_mass = torch.logaddexp(raw_slot + torch.log1p(-n * slot_floor), slot_floor.log())
        gate = wait + math.log(p_wait / (1 - p_wait))
        play = F.logsigmoid(-gate) + log_slot_mass
        cmd = torch.cat((F.logsigmoid(gate), play), 1)
    else:
        cmd = torch.cat((wait, slot), 1)
    return masked_logs(cmd, command_mask)


class PublicFeatures:
    def register_entity_scale(self):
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

    def embed(self, ids, entity=False):
        features = self.entity_static if entity else self.card_static
        return torch.cat((self.word(ids), features[ids]), -1)

    def entity_features(self, e):
        flag_value = e[..., 9].long()
        flags = (flag_value[..., None] >> self.flag_bits) & 1
        continuous = (e[..., 1:] / self.entity_scale).clamp(-4, 4)
        max_hp = e[..., 8].clamp_min(1)
        extras = tuple((e[..., i] / max_hp).clamp(0, 1)[..., None] for i in (7, 15))
        return torch.cat(
            (self.embed(e[..., 0].long(), entity=True), continuous, *extras, flags.float()), -1
        )


