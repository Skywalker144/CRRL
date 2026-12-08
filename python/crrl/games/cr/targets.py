"""M1 privileged supervision, computed outside the policy observations."""

import numpy as np
import torch
from torch.nn import functional as F
from ..base import MetricRatio, to_device

from .arena import _packing
from .battle import AUX_HORIZONS

# Balance the reduced losses before applying the profile's auxiliary_weight.
LEAGUE_AUX_WEIGHTS = {
    "resource_diff": 0.070,
    "enemy_deck": 0.010,
    "enemy_cycle": 0.019,
    "future_lanes": 0.074,
    "future_spatial": 0.018,
}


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
        self.resources, self.cycles, self.lanes, self.spatial = [], [], [], []
        self.revealed = []
        vocab = arena.v.vocabulary
        other = arena.rows ^ 1
        self.card_ids = np.sort(arena.dealt.reshape(arena.b, 8)[other] - 1, axis=-1)
        self.deck_columns = np.searchsorted(arena.audited_ids, self.card_ids + 1).astype(np.int16)
        fields = arena.training_entities
        self.unit_fields = (fields["entity.present"], *(fields["entity." + k + ".true"]
                            for k in ("kind", "side", "flags", "row", "hp", "max_hp", "x", "y")))
        self.cost = np.array([arena.catalog.unit_elixir.get(n, 0) for n in vocab], np.float32)
        self.role = np.array([
            -1 if (entity := arena.catalog.entities.get(name)) is None else
            0 if entity["building"] else 1 if entity["flies"] else 2
            for name in vocab
        ], dtype=np.int8)

    def record(self, arena):
        self.revealed.append(arena.get("enemy_seen").astype(np.int16) + 1)
        if arena.native_packing:
            field, heat = _packing.unit_targets(
                self.unit_fields, arena.flips, self.cost, self.role, arena.s.kinds["character"],
                arena.s.kinds.get("building", -1), arena.s.flags["alive"],
            )
        else:
            field, heat = self.numpy_unit_targets(arena)
        self.spatial.append(heat)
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
        # Refill can leave cards beyond the first four queue positions. Those stay ignored.
        self.cycles.append(cycle)

        hp = arena.tower_hp()[:, [1, 2, 4, 5]].astype(np.float32)
        hp[arena.flips] = hp[arena.flips][:, [1, 0, 3, 2]]
        self.lanes.append(np.column_stack((hp, (arena.get("crowns") -
                                                arena.get("crowns_enemy")).astype(np.float32))))

    def numpy_unit_targets(self, arena):
        fields = arena.training_entities
        def read(key):
            return fields["entity." + key + ".true"]

        absolute_side = read("side")
        ids = read("row")
        kind = read("kind")
        units = kind == arena.s.kinds["character"]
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
        return field, heat

    def targets(self, live):
        resources = np.stack(self.resources)
        later, resource_valid = future_labels(resources[..., 1], live, 40)
        resource_diff = np.concatenate((resources, (later - resources[..., 1])[..., None]), -1)
        resource_diff[..., 2] *= resource_valid
        lanes = np.stack(self.lanes)
        towers, lane_valid = zip(*(future_labels(lanes, live, h) for h in AUX_HORIZONS))
        lane_delta = [(t - lanes) * v[..., None] for t, v in zip(towers, lane_valid)]
        spatial, spatial_valid = future_labels(np.stack(self.spatial), live, 20)
        return dict(
            aux_resource_diff=resource_diff,
            aux_resource_future_valid=resource_valid,
            enemy_deck_columns=self.deck_columns,
            aux_enemy_cycle=np.stack(self.cycles),
            aux_enemy_revealed=np.stack(self.revealed),
            aux_future_lanes=np.stack(lane_delta, axis=2),
            aux_future_lanes_valid=np.stack(lane_valid, axis=2),
            aux_future_spatial=spatial,
            aux_future_spatial_valid=spatial_valid,
        )



def card_auxiliary(logits, columns, classes, revealed, candidate_ids, active, *, metrics=None):
    """Learn marginal membership and condition cycle labels on actual deck members."""
    membership, cycles = logits[..., 0], logits[..., 1:]
    played = (revealed[..., None] == candidate_ids).any(dim=1)
    active = active[None, :].expand_as(played)
    remaining = 8 - played.sum(dim=1, keepdim=True)
    unseen = active & ~played
    count = unseen.sum(dim=1, keepdim=True)
    uncertain = unseen & (remaining > 0) & (remaining < count)
    # The base odds correspond to a uniform subset of the remaining candidates.
    offset = remaining.clamp_min(1).float().log() - (count - remaining).clamp_min(1).float().log()
    membership = membership + offset
    labels = torch.zeros_like(membership).scatter_(1, columns, 1)
    bce = F.binary_cross_entropy_with_logits(membership.masked_fill(~uncertain, 0), labels, reduction="none")
    unknown = uncertain.sum(dim=1)
    per_row = (bce * uncertain).sum(dim=1) / unknown.clamp_min(1)
    deck_loss = per_row.sum() / (unknown > 0).sum().clamp_min(1)

    deck_cycles = cycles.gather(1, columns[..., None].expand(-1, -1, 5))
    cycle_error = F.cross_entropy(deck_cycles.transpose(1, 2), classes, reduction="none")
    if metrics is not None:
        with torch.no_grad():
            known = played | (unseen & (remaining == count))
            log_membership = torch.where(uncertain, F.logsigmoid(membership),
                                         torch.zeros_like(membership).masked_fill(~known, -torch.inf))
            # Stable sorting breaks ties by the canonical ascending vocabulary IDs.
            hand_rank = log_membership + cycles.log_softmax(-1)[..., 0]
            top4 = hand_rank.argsort(dim=1, descending=True, stable=True)[:, :4]
            # Rank actual public reveals first even when an unknown sigmoid rounds to one.
            deck_rank = membership.masked_fill(~uncertain, -torch.inf).masked_fill(known, torch.inf)
            top8 = deck_rank.argsort(dim=1, descending=True, stable=True)[:, :8]
            hand = torch.zeros_like(labels).scatter_(1, columns, (classes == 0).float())
            complete = hand.sum(1) == 4
            hand_correct = hand.gather(1, top4).mean(1)
            deck_correct = labels.gather(1, top8).mean(1)
            revealed_count = played.sum(1)
            valid = classes >= 0
            correct = deck_cycles.argmax(-1) == classes
            seen_hand = complete & (revealed_count >= 4)
            seen_cycle = valid & (revealed_count[:, None] == 8)
            metrics.update(
                aux_deck_loss=MetricRatio(per_row.sum(), (unknown > 0).sum()),
                aux_cycle_loss=MetricRatio(cycle_error.sum(), valid.sum()),
                aux_deck_acc=MetricRatio(deck_correct.sum(), torch.ones_like(deck_correct).sum()),
                aux_hand_acc=MetricRatio((hand_correct * complete).sum(), complete.sum()),
                aux_hand_acc_rev4=MetricRatio((hand_correct * seen_hand).sum(), seen_hand.sum()),
                aux_cycle_acc=MetricRatio((correct & valid).sum(), valid.sum()),
                aux_cycle_acc_rev8=MetricRatio((correct & seen_cycle).sum(), seen_cycle.sum()),
            )
            buckets = {
                "0_3": revealed_count <= 3,
                "4_7": (revealed_count >= 4) & (revealed_count <= 7),
                "8_8": revealed_count == 8,
                **{str(r): revealed_count == r for r in range(4)},
                "4p": revealed_count >= 4,
            }
            for suffix, support in buckets.items():
                metrics[f"aux_deck_acc_rev{suffix}"] = MetricRatio(
                    (deck_correct * support).sum(), support.sum(),
                )
    return deck_loss, cycle_error


def auxiliary(prediction, targets, index, mask, device, candidate_ids, active_cards, *, metrics=None):
    def get(key):
        return to_device(targets["aux_" + key][index], device)[mask]

    def mean(error, valid):
        return (error * valid).sum() / valid.sum().clamp_min(1)

    resource, cards, towers, spatial = prediction.aux
    diff = get("resource_diff")
    resource_values = resource[mask]
    resource_error = F.smooth_l1_loss(resource_values, diff, beta=0.1, reduction="none")
    future = get("resource_future_valid")
    resource_loss = ((resource_error[:, :2].sum() + (resource_error[:, 2] * future).sum())
                     / (2 * len(resource_error) + future.sum()).clamp_min(1))
    columns = to_device(targets["enemy_deck_columns"][index[1]], device)[mask].long()
    cycle_class = get("enemy_cycle").long()
    revealed = get("enemy_revealed").long()
    deck_loss, cycle_error = card_auxiliary(
        cards[mask], columns, cycle_class, revealed, candidate_ids, active_cards, metrics=metrics,
    )
    if metrics is not None:
        metrics["aux_elixir_mae"] = 10.0 * (resource_values[:, 0].detach() - diff[:, 0]).abs().mean()
    tower_error = F.smooth_l1_loss(towers[mask], get("future_lanes"), beta=0.1,
                                  reduction="none").mean(-1)
    bits = torch.arange(8, device=device)
    heat = ((get("future_spatial")[..., None] >> bits) & 1).flatten(-2).float()
    spatial_error = F.binary_cross_entropy_with_logits(
        spatial[mask], heat, pos_weight=torch.tensor(8.0, device=device), reduction="none"
    ).mean((1, 2))
    weights = LEAGUE_AUX_WEIGHTS
    return (weights["resource_diff"] * resource_loss
            + weights["enemy_deck"] * deck_loss
            + weights["enemy_cycle"] * mean(cycle_error, cycle_class >= 0)
            + weights["future_lanes"] * mean(tower_error, get("future_lanes_valid"))
            + weights["future_spatial"] * mean(spatial_error, get("future_spatial_valid")))
