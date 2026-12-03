"""Entity attention, recurrent belief and conditional action distributions."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence
from torch.utils.checkpoint import checkpoint

from ...core.action_space import ActionTree, Head, chosen, masked_logs, row as command_row
from ..base import to_device
from .arena import CHAMPIONS, Cmd, FIELDS, NUM_CMDS, NUM_DIRS, NUM_DISTS, NUM_ENTITY_KINDS, OBS_NAMES, global_fields

FIGHTER_CARDINALITIES = (len(CHAMPIONS), 4, NUM_CMDS, 3, 2, 4, 5, 2)
ENTITY_CARDINALITIES = (4, NUM_ENTITY_KINDS, 2)


def tensor_obs(obs, device):
    return {key: to_device(value, device) for key, value in obs.items()}


class FiLM(nn.Module):
    def __init__(self, condition_dim, width):
        super().__init__()
        self.affine = nn.Linear(condition_dim, 2 * width)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x, condition):
        scale, shift = self.affine(condition).chunk(2, dim=-1)
        return x * (1 + scale) + shift


class EntityBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head_dim = width // 4
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(approximate="tanh"), nn.Linear(2 * width, width))

    def forward(self, tokens, mask):
        batch, length, width = tokens.shape
        q, k, v = self.qkv(self.norm(tokens)).reshape(batch, length, 3, 4, self.head_dim).permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        tokens = tokens + self.output(attention.transpose(1, 2).reshape(batch, length, width))
        return tokens + self.ff(tokens)


class ObservationEncoder(nn.Module):
    def __init__(self, width, entity_dim, privileged=False, bushes=False):
        super().__init__()
        if entity_dim < 4 or entity_dim % 4:
            raise ValueError("entity_dim must be a positive multiple of four")
        self.privileged = privileged
        self.condition_dim = 32
        self.fighter_embeddings = nn.ModuleList(
            nn.Embedding(n, 16 if i == 0 else 4) for i, n in enumerate(FIGHTER_CARDINALITIES))
        self.side = nn.Embedding(2, 4)
        self.last_cmd = nn.Embedding(NUM_CMDS, 8)
        self.entity_embeddings = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(ENTITY_CARDINALITIES, (4, 12, 4)))
        f_dim = 16 + 4 * len(FIGHTER_CARDINALITIES)
        g_dim = len(global_fields(bushes)) + (len(OBS_NAMES["privileged_feat"]) if privileged else 0)
        self.global_token = nn.Linear(g_dim + 8, entity_dim)
        self.fighter_token = nn.Linear(len(OBS_NAMES["fighter_feat"]) + f_dim, entity_dim)
        self.entity_token = nn.Linear(len(OBS_NAMES["entity_feat"]) + 20, entity_dim)
        self.blocks = nn.ModuleList(EntityBlock(entity_dim) for _ in range(2))
        self.pool = nn.Sequential(nn.Linear(4 * entity_dim, width), nn.LayerNorm(width), nn.GELU(approximate="tanh"))
        self.film = FiLM(self.condition_dim, width)

    def forward(self, obs):
        leading = obs["global_feat"].shape[:-1]
        g = obs["global_feat"]
        if self.privileged:
            g = torch.cat((g, obs["privileged_feat"]), dim=-1)
        # Index embedding tables with integer IDs, including under autocast.
        last = self.last_cmd(obs["global_cats"][..., FIELDS["global_cats"]["last_cmd"]].long())
        g = self.global_token(torch.cat((g, last), dim=-1)).flatten(0, len(leading)-1)

        fighter = obs["fighter_cats"].long()
        f_emb = [embedding(fighter[..., i]) for i, embedding in enumerate(self.fighter_embeddings)]
        condition = f_emb[0].flatten(-2)
        side = self.side.weight.expand(*leading, -1, -1)
        f = self.fighter_token(torch.cat((obs["fighter_feat"], *f_emb, side), dim=-1)).flatten(0, len(leading)-1)

        entity = obs["entity_cats"].long()
        e_emb = [embedding(entity[..., i]) for i, embedding in enumerate(self.entity_embeddings)]
        e = self.entity_token(torch.cat((obs["entity_feat"], *e_emb), dim=-1)).flatten(0, len(leading)-1)
        entity_mask = obs["entity_mask"].flatten(0, len(leading)-1)
        tokens = torch.cat((g[:, None], f, e), dim=1)
        mask = torch.cat((entity_mask.new_ones((len(g), 3)), entity_mask), dim=-1)
        for block in self.blocks:
            if torch.is_grad_enabled() and tokens.shape[0] * tokens.shape[1] > 131072:
                tokens = checkpoint(block, tokens, mask, use_reentrant=False, preserve_rng_state=False)
            else:
                tokens = block(tokens, mask)
        entities = tokens[:, 3:].masked_fill(~entity_mask[..., None], 0)
        pooled = entities.sum(1) / entity_mask.sum(1, keepdim=True).clamp_min(1).to(tokens.dtype)
        joined = torch.cat((tokens[:, :3].flatten(1), pooled), dim=-1).unflatten(0, leading)
        return self.film(self.pool(joined), condition), condition


class ResidualLSTM(nn.Module):
    def __init__(self, width, layers, condition_dim):
        super().__init__()
        if layers not in (1, 2, 3):
            raise ValueError("LSTM requires one to three layers")
        self.width = width
        self.layers = nn.ModuleList(nn.LSTM(width, width) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.film = FiLM(condition_dim, width)
        for layer in self.layers:
            with torch.no_grad():
                layer.bias_ih_l0[width:2*width].fill_(1.)
                layer.bias_hh_l0[width:2*width].zero_()

    def initial(self, batch, device):
        return torch.zeros((2, len(self.layers), batch, self.width), device=device)

    def forward(self, x, condition, hidden):
        states = []
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            y, state = layer(x, (hidden[0, i:i+1].to(x.dtype).contiguous(),
                                 hidden[1, i:i+1].to(x.dtype).contiguous()))
            x = norm(x + y)
            states.append(torch.cat(state, dim=0))
        return self.film(x, condition), torch.stack(states, dim=1).float()

    def rehydrate(self, packed, hidden=None):
        states = []
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            if hidden is None:
                y, state = layer(packed)
            else:
                h_i = (hidden[0, i:i+1].to(packed.data.dtype).contiguous(),
                       hidden[1, i:i+1].to(packed.data.dtype).contiguous())
                y, state = layer(packed, h_i)
            states.append(torch.cat(state, dim=0))
            packed = PackedSequence(norm(packed.data + y.data), *packed[1:])
        return torch.stack(states, dim=1).float()


class PrefixOrder:
    """Time-major packed LSTM order, shared by policies reading the same prefixes."""

    def __init__(self, lengths, device):
        lengths, order = lengths.sort(descending=True)
        live = torch.arange(int(lengths[0]))[:, None] < lengths[None, :]
        self.times, seats = live.nonzero(as_tuple=True)
        self.seats = order[seats]
        self.sizes = live.sum(1)
        self.order, self.inverse = order.to(device), order.argsort().to(device)

    def rehydrate(self, model, obs, hidden=None):
        encoded = torch.cat([
            model.encoder({k: v[start:start + 4096] for k, v in obs.items()})[0]
            for start in range(0, len(self.times), 4096)
        ])
        packed = PackedSequence(encoded, self.sizes, self.order, self.inverse)
        return model.recurrent.rehydrate(packed, hidden)


def _rehydrate(model, obs, lengths, hidden):
    device = obs["global_feat"].device
    prefix = PrefixOrder(lengths, device)
    times, seats = prefix.times.to(device), prefix.seats.to(device)
    # Padding can contain stale category IDs. Gather only live episode rows.
    return prefix.rehydrate(model, {k: v[times, seats] for k, v in obs.items()}, hidden)


class ActionLogits(NamedTuple):
    cmd: torch.Tensor
    direction: torch.Tensor
    distance: torch.Tensor

    def at(self, index):
        return ActionLogits(*(v[index] for v in self))


class Auxiliary(NamedTuple):
    hp: torch.Tensor
    position: torch.Tensor
    velocity: torch.Tensor
    cast: torch.Tensor


class ActionHead(nn.Module):
    def __init__(self, width, aim_bias):
        super().__init__()
        dim = max(32, width // 2)
        self.command = nn.Linear(width, NUM_CMDS)
        self.direction = nn.Linear(width, NUM_CMDS * NUM_DIRS, bias=bool(aim_bias))
        self.dist_base = nn.Linear(width, dim)
        self.cmd_emb = nn.Embedding(NUM_CMDS, dim)
        self.dir_emb = nn.Embedding(NUM_DIRS, dim)
        self.dir_geometry = nn.Linear(2, dim, bias=False)
        self.dist_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, NUM_DISTS))
        offsets = torch.arange(NUM_DIRS) * (math.tau / NUM_DIRS)
        self.register_buffer("geometry", torch.stack((offsets.cos(), offsets.sin()), dim=-1))
        for layer in (self.command, self.direction, self.dist_mlp[-1]):
            nn.init.normal_(layer.weight, std=.01)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        if aim_bias:
            bias = self.direction.bias.unflatten(0, (NUM_CMDS, NUM_DIRS))
            with torch.no_grad():
                bias[Cmd.Q:].copy_(self.geometry[:, 0] * aim_bias)

    def first_two(self, trunk):
        direction = self.direction(trunk).unflatten(-1, (NUM_CMDS, NUM_DIRS))
        return self.command(trunk).float(), direction.float(), self.dist_base(trunk)

    def distance(self, base, cmd, direction):
        conditioned = (base + self.cmd_emb(cmd).to(base.dtype) + self.dir_emb(direction).to(base.dtype)
                       + self.dir_geometry(self.geometry[direction]).to(base.dtype))
        return self.dist_mlp(conditioned).float()


class Policy(nn.Module):
    def __init__(self, width=256, layers=2, auxiliary=True, aim_bias=1.1, entity_dim=128, *, bushes=False):
        super().__init__()
        self.encoder = ObservationEncoder(width, entity_dim, bushes=bushes)
        self.recurrent = ResidualLSTM(width, layers, self.encoder.condition_dim)
        self.action_film = FiLM(self.encoder.condition_dim, width)
        self.actor = ActionHead(width, aim_bias)
        self.value = nn.Linear(width, 1)
        self.aux = nn.Linear(width, 4 + NUM_CMDS + 2) if auxiliary else None

    def initial(self, batch, device):
        return self.recurrent.initial(batch, device)

    def rehydrate(self, obs, lengths, hidden=None):
        return _rehydrate(self, obs, lengths, hidden)

    def forward(self, obs, h, *, auxiliary=True):
        encoded, condition = self.encoder(obs)
        features, h = self.recurrent(encoded, condition, h)
        value = self.value(features).squeeze(-1).float()
        aux = None
        if auxiliary and self.aux is not None:
            hp, pos, vel, cast = self.aux(features).float().split((2, 2, 2, NUM_CMDS), dim=-1)
            aux = Auxiliary(hp.tanh(), pos, vel, cast)
        return self.action_film(features, condition), value, aux, h

    def distribution(self, trunk, obs):
        cmd, direction, base = self.actor.first_two(trunk)
        commands = torch.arange(NUM_CMDS, device=base.device)[:, None]
        dirs = torch.arange(NUM_DIRS, device=base.device)
        distance = self.actor.distance(base[..., None, None, :], commands, dirs)
        return ActionTree.from_logits(cmd, obs["legal_cmd"], Head(direction, obs["uses_dir"]),
                                      Head(distance, obs["uses_dist"], parent=0))

    def sample(self, trunk, obs, generator=None, temperature=1.):
        cmd, direction, base = self.actor.first_two(trunk)

        def pick(logits):
            if temperature <= torch.finfo(logits.dtype).tiny:
                return logits.argmax(dim=-1)
            noise = torch.empty_like(logits).exponential_(generator=generator)
            return ((logits - logits.amax(-1, keepdim=True)) / temperature - noise.log()).argmax(dim=-1)

        c = pick(cmd.masked_fill(~obs["legal_cmd"], -torch.inf))
        d = pick(command_row(direction, c)) * chosen(obs["uses_dir"], c)
        distance = self.actor.distance(base, c, d)
        s = pick(distance) * chosen(obs["uses_dist"], c)
        return torch.stack((c, d, s), dim=-1), ActionLogits(cmd, direction, distance)

    def act(self, obs, hidden, generator=None, temperature=1.):
        trunk, value, _, hidden = self(obs, hidden, auxiliary=False)
        action, logits = self.sample(trunk, obs, generator, temperature)
        return action, logits, value, hidden


class PrivilegedCritic(nn.Module):
    def __init__(self, width=256, layers=2, entity_dim=128, *, command_values=False, bushes=False):
        super().__init__()
        self.encoder = ObservationEncoder(width, entity_dim, privileged=True, bushes=bushes)
        self.recurrent = ResidualLSTM(width, layers, self.encoder.condition_dim)
        self.value = nn.Sequential(nn.Linear(width, width), nn.GELU(approximate="tanh"), nn.Linear(width, 1))
        self.command_value = nn.Linear(width, NUM_CMDS) if command_values else None
        if self.command_value is not None:
            nn.init.zeros_(self.command_value.weight)
            nn.init.zeros_(self.command_value.bias)

    def initial(self, batch, device):
        return self.recurrent.initial(batch, device)

    def rehydrate(self, privileged, lengths, hidden=None):
        return _rehydrate(self, privileged, lengths, hidden)

    def evaluate(self, privileged, hidden, *, with_q):
        encoded, condition = self.encoder(privileged)
        features, hidden = self.recurrent(encoded, condition, hidden)
        value = self.value(features).squeeze(-1).float()
        q = self.command_value(features).float() if with_q and self.command_value is not None else None
        return value, hidden, q

    def forward(self, privileged, hidden):
        value, hidden, _ = self.evaluate(privileged, hidden, with_q=False)
        return value, hidden


def logs(logits, legal):
    return ActionLogits(masked_logs(logits.cmd, legal),
                        F.log_softmax(logits.direction.float(), dim=-1),
                        F.log_softmax(logits.distance.float(), dim=-1))


def sample_terms(distributions, action, obs):
    cmd, direction, distance = action.long().unbind(-1)
    return torch.stack((chosen(distributions.cmd, cmd),
                        chosen(command_row(distributions.direction, cmd), direction)
                        .masked_fill(~chosen(obs["uses_dir"], cmd), 0),
                        chosen(distributions.distance, distance)
                        .masked_fill(~chosen(obs["uses_dist"], cmd), 0)), -1)


def reset_hidden(hidden, done):
    return hidden.masked_fill(done[None, None, :, None], 0.)
