"""M1 privileged supervision, computed outside the policy observations."""

import numpy as np
import torch
from torch.nn import functional as F

from .battle import AUX_HORIZONS
from .catalog import CLASSIC_DECKS, mirror_deck

LEAGUE_AUX_WEIGHTS = (0.070, 0.019, 0.0, 0.0, 0.074, 0.018)


def future_labels(lead, live, horizon=40):
    """Only label decisions with a still-live public observation exactly horizon steps later."""
    labels = np.zeros_like(lead)
    valid = np.zeros_like(live)
    labels[:-horizon] = lead[horizon:]
    valid[:-horizon] = live[:-horizon] & live[horizon:]
    labels[~valid] = 0
    return labels, valid


class LeagueTargets:
    """Privileged labels read after policy sampling, outside observation and actor packets."""

    def __init__(self, arena):
        self.resources, self.cycles, self.lanes, self.spatial, self.plays = [], [], [], [], []
        self.last_plays = np.zeros(arena.b, dtype=np.int32)
        vocab = arena.v.vocabulary
        deck = mirror_deck(arena.catalog.names)
        ids = np.asarray([arena.pool_index[n] - 1 for n in deck])
        # Fixed mirrors use deck order; mixed decks use vocabulary order per opponent.
        self.card_ids = (np.broadcast_to(ids, (arena.b, 8)) if len(ids) == 8 else
                         np.sort(arena.dealt.reshape(arena.b, 8)[arena.rows ^ 1] - 1, axis=-1))
        self.cost = np.array([arena.catalog.unit_elixir.get(n, 0) for n in vocab], np.float32)
        self.role = np.full(len(vocab), -1, np.int8)
        self.pekka = deck == CLASSIC_DECKS["pekka-bridge"]
        if self.pekka:
            for i, group in enumerate((("Pekka",), ("BattleRam", "Barbarian"),
                                      ("Assassin", "Ghost", "ElectroWizard", "EliteArcher"))):
                self.role[[arena.v.card_id(name) for name in group]] = i
        else:
            for name in arena.catalog.unit_elixir:
                entity = arena.catalog.entities[name]
                self.role[arena.v.card_id(name)] = 0 if entity["building"] else 1 if entity["flies"] else 2

    def record(self, arena):
        fields = arena.training_entities
        def read(key):
            return fields["entity." + key + ".true"]

        absolute_side = read("side")
        ids = read("row")
        kind = read("kind")
        units = kind == arena.s.kinds["character"]
        if not self.pekka:
            units |= kind == arena.s.kinds.get("building", -1)
        troops = (
            (fields["entity.present"] != 0) & units
            & ((read("flags") & arena.s.flags["alive"]) != 0) & (absolute_side < 2)
            & (absolute_side >= 0) & (ids >= 0)
        )
        game, ent = np.nonzero(troops)
        side, ids = absolute_side[game, ent], ids[game, ent]
        hp = read("hp")[game, ent] / read("max_hp")[game, ent].clip(min=1)
        value = hp.clip(0, 1) * self.cost[ids]
        field = np.bincount(2 * game + side, weights=value, minlength=arena.b).astype(np.float32)
        available = arena.available_elixir().astype(np.float32)
        other = arena.rows ^ 1
        elixir_diff = available - available[other]
        self.resources.append(np.column_stack((elixir_diff, elixir_diff + field - field[other])) / 10)

        hands = arena.get("hand_card")[other]
        queue = arena.get("queue")[other, :4]
        cycle = np.full((arena.b, 8), -100, dtype=np.int8)
        cycle[(hands[..., None] == self.card_ids[:, None, :]).any(1)] = 0
        seat, index, card = np.nonzero(queue[..., None] == self.card_ids[:, None, :])
        cycle[seat, card] = index + 1
        # A refill can temporarily put a fifth card in the queue. Its class is outside 0..4.
        self.cycles.append(cycle)

        hp = arena.tower_hp()[:, [1, 2, 4, 5]].astype(np.float32)
        hp[arena.flips] = hp[arena.flips][:, [1, 0, 3, 2]]
        self.lanes.append(np.column_stack((hp, (arena.get("crowns") -
                                                arena.get("crowns_enemy")).astype(np.float32))))

        roles = self.role[ids]
        known = roles >= 0
        game, ent, side, roles = (v[known] for v in (game, ent, side, roles))
        heat = np.zeros((arena.b, 6, 72), dtype=np.uint8)
        x, y = (read(k)[game, ent] for k in ("x", "y"))
        for viewer in (0, 1):
            seat = 2 * game + viewer
            mirror = (viewer == 0) ^ arena.flips[seat]
            sx = np.where(mirror, 18000 - x, x)
            sy = y if viewer == 0 else 32000 - y
            cell = (sy // 1000).clip(0, 31) * 18 + (sx // 1000).clip(0, 17)
            np.bitwise_or.at(heat, (seat, 3 * (viewer != side) + roles, cell // 8),
                             1 << (cell % 8))
        self.spatial.append(heat)

    def record_plays(self, arena, live):
        counts = arena.own["own.plays.count"].reshape(-1)
        new = counts - self.last_plays
        self.last_plays[:] = counts
        opponent = np.flatnonzero((new > 0) & live)
        labels = np.zeros((arena.b, 2), dtype=np.int8)
        if len(opponent):
            first = new[opponent] - 1
            viewer = opponent ^ 1
            cards = arena.own["own.plays.card"].reshape(arena.b, -1)[opponent, first]
            x = arena.own["own.plays.x"].reshape(arena.b, -1)[opponent, first]
            # The opponent's native frame is rotated by 180 degrees from the learning seat.
            x = np.where(arena.flips[viewer], x, 18000 - x)
            match = cards[:, None] == self.card_ids[viewer]
            labels[viewer, 0] = np.where(match.any(1), 1 + match.argmax(1), 0)
            labels[viewer, 1] = x >= 9000
        self.plays.append(labels)

    def targets(self, live):
        resources = np.stack(self.resources)
        later, resource_valid = future_labels(resources[..., 1], live, 40)
        resource_diff = np.concatenate((resources, (later - resources[..., 1])[..., None]), -1)
        resource_diff[..., 2] *= resource_valid
        lanes = np.stack(self.lanes)
        towers, lane_valid = zip(*(future_labels(lanes, live, h) for h in AUX_HORIZONS))
        lane_delta = [(t - lanes) * v[..., None] for t, v in zip(towers, lane_valid)]
        spatial, spatial_valid = future_labels(np.stack(self.spatial), live, 20)
        plays = np.stack(self.plays)
        first_play = np.zeros_like(plays)
        for offset in reversed(range(min(12, len(live)))):
            tail = plays[offset:]
            valid = live[offset:] & (tail[..., 0] > 0)
            first_play[:len(tail)][valid] = tail[valid]
        return dict(
            aux_resource_diff=resource_diff,
            aux_resource_future_valid=resource_valid,
            aux_enemy_cycle=np.stack(self.cycles),
            aux_enemy_next_play=first_play[..., 0],
            aux_enemy_next_lane=first_play[..., 1],
            aux_future_lanes=np.stack(lane_delta, axis=2),
            aux_future_lanes_valid=np.stack(lane_valid, axis=2),
            aux_spatial=spatial,
            aux_spatial_valid=spatial_valid,
        )



def auxiliary(prediction, targets, index, mask, device, *, metrics=None):
    def get(key):
        return torch.as_tensor(targets["aux_" + key][index], device=device)[mask]

    def mean(error, valid):
        return (error * valid).sum() / valid.sum().clamp_min(1)

    resource, cycle, _, _, towers, spatial = prediction.aux
    diff = get("resource_diff")
    resource_values = resource[mask]
    resource_error = F.smooth_l1_loss(resource_values, diff, beta=0.1, reduction="none")
    future = get("resource_future_valid")
    resource_loss = ((resource_error[:, :2].sum() + (resource_error[:, 2] * future).sum())
                     / (2 * len(resource_error) + future.sum()).clamp_min(1))
    cycle_class = get("enemy_cycle").long()
    cycle_logits = cycle[mask]
    cycle_error = F.cross_entropy(cycle_logits.transpose(1, 2), cycle_class, reduction="none")
    if metrics is not None:
        with torch.no_grad():
            known = cycle_class >= 0
            hand = cycle_class == 0
            top4 = cycle_logits.softmax(-1)[..., 0].topk(4, dim=1).indices
            complete = hand.sum(1) == 4
            cycle_correct = (cycle_logits.argmax(-1) == cycle_class).float()
            hand_correct = hand.gather(1, top4).float().mean(1)
            # Empty supports yield NaN on device and are omitted by minibatch reduction.
            metrics.update(aux_cycle_acc=(cycle_correct * known).sum() / known.sum(),
                           aux_hand_acc=(hand_correct * complete).sum() / complete.sum(),
                           aux_elixir_mae=10.0 * (resource_values[:, 0] - diff[:, 0]).abs().mean())
    tower_error = F.smooth_l1_loss(towers[mask], get("future_lanes"), beta=0.1,
                                  reduction="none").mean(-1)
    bits = torch.arange(8, device=device)
    heat = ((get("spatial")[..., None] >> bits) & 1).flatten(-2).float()
    spatial_error = F.binary_cross_entropy_with_logits(
        spatial[mask], heat, pos_weight=torch.tensor(8.0, device=device), reduction="none"
    ).mean((1, 2))
    resource_w, cycle_w, _, _, tower_w, spatial_w = LEAGUE_AUX_WEIGHTS
    return (resource_w * resource_loss + cycle_w * mean(cycle_error, cycle_class >= 0)
            + tower_w * mean(tower_error, get("future_lanes_valid"))
            + spatial_w * mean(spatial_error, get("spatial_valid")))
