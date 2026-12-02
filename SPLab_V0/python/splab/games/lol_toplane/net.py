"""Entity attention and command-conditional policies for top lane."""

import torch
from torch import nn

from ...core.action_space import ActionTree, Head
from . import Cmd, FIELDS, ITEMS, Kind, N_DIR, N_DIST, _toplane


class EntityTransformer(nn.Module):
    """Global and fighter tokens attend to all observed lane entities in linear space."""

    def __init__(self, width=96, layers=2, heads=4):
        super().__init__()
        if width < heads or width % heads or layers < 1:
            raise ValueError("Expected a positive layer count and width divisible by heads")
        for field, scales in _toplane.SCALES.items():
            self.register_buffer(field + "_scale", torch.tensor(scales), persistent=False)
        self.global_token = nn.Linear(len(FIELDS["global"]), width)
        self.fighter_token = nn.Linear(len(FIELDS["fighters"]), width)
        self.entity_token = nn.Linear(len(FIELDS["entities"]), width)
        self.kind = nn.Embedding(len(Kind), width)
        self.item = nn.Embedding(len(ITEMS) + 1, width, padding_idx=0)
        self.seat = nn.Parameter(torch.zeros(2, width))
        self.read = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            width, heads, width * 2, dropout=0, activation="gelu", batch_first=True, norm_first=True
        ) for _ in range(layers))
        self.out = nn.LayerNorm(width)

    def forward(self, obs):
        leading = obs["global"].shape[:-1]
        glob = self.global_token(obs["global"].reshape(-1, len(self.global_scale)) / self.global_scale)
        fighters = obs["fighters"].reshape(-1, 2, len(self.fighters_scale))
        slots = FIELDS["fighters"]["slot0"]
        inventory = fighters[..., slots:slots + 6].long() + 1
        tokens = self.fighter_token(fighters / self.fighters_scale) + self.seat + self.item(inventory).sum(-2)
        queries = torch.cat((glob.unsqueeze(1), tokens), 1)
        units = obs["entities"].reshape(len(glob), -1, len(self.entities_scale))
        entities = self.entity_token(units / self.entities_scale) + self.kind(units[..., FIELDS["entities"]["kind"]].long())
        padding = ~obs["entity_mask"].reshape(len(glob), -1)
        read, _ = self.read(queries, entities, entities, key_padding_mask=padding, need_weights=False)
        queries = queries + read
        present = obs["fighter_mask"].reshape(-1, 2)
        hidden = ~torch.cat((torch.ones_like(present[:, :1]), present), -1)
        for block in self.blocks:
            queries = block(queries, src_key_padding_mask=hidden)
        return self.out(queries[:, 0]).reshape(*leading, -1)


class Policy(nn.Module):
    def __init__(self, width=96, layers=2, heads=4):
        super().__init__()
        self.encoder = EntityTransformer(width, layers, heads)
        self.command = nn.Linear(width, len(Cmd))
        self.direction = nn.Linear(width, len(Cmd) * N_DIR)
        self.distance = nn.Linear(width, len(Cmd) * N_DIR * N_DIST)
        self.shop = nn.Linear(width, len(ITEMS))
        self.value = nn.Linear(width, 1)
        commands = torch.arange(len(Cmd))
        for name, choices in (
            ("uses_dir", [Cmd.MOVE, Cmd.Q, Cmd.W, Cmd.E, Cmd.FLASH]),
            ("uses_dist", [Cmd.MOVE, Cmd.E, Cmd.FLASH]),
            ("uses_shop", [Cmd.BUY]),
        ):
            self.register_buffer(name, torch.isin(commands, torch.tensor(choices)), persistent=False)

    def forward(self, obs):
        trunk = self.encoder(obs)
        legal = obs["legal_cmd"]
        direction = self.direction(trunk).unflatten(-1, (len(Cmd), N_DIR))
        distance = self.distance(trunk).unflatten(-1, (len(Cmd), N_DIR, N_DIST))
        shop = self.shop(trunk).unsqueeze(-2).expand(*legal.shape, len(ITEMS))
        tree = ActionTree.from_logits(
            self.command(trunk), legal,
            Head(direction, self.uses_dir.expand_as(legal)),
            Head(distance, self.uses_dist.expand_as(legal), parent=0),
            Head(shop, self.uses_shop.expand_as(legal), obs["legal_shop"].unsqueeze(-2)),
        )
        return tree, self.value(trunk).squeeze(-1)


class PrivilegedCritic(nn.Module):
    def __init__(self, width=96, layers=2, heads=4, command_values=True):
        super().__init__()
        self.encoder = EntityTransformer(width, layers, heads)
        self.value = nn.Linear(width, 1)
        self.q = nn.Linear(width, len(Cmd)) if command_values else None

    def forward(self, private):
        features = self.encoder(private)
        return self.value(features).squeeze(-1), self.q(features) if self.q is not None else None
