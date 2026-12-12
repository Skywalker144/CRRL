"""M1 privileged supervision, computed outside the policy observations."""

from collections import deque

import numpy as np
import torch
from torch.nn import functional as F
from ..base import MetricRatio, to_device

from .arena import _packing
from .battle import AUX_HORIZONS, MAX_ENTITY_TOKENS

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


class V5Targets(LeagueTargets):
    def __init__(self, arena):
        super().__init__(arena)
        self.terminal = np.zeros((arena.b, 7), np.float32)
        names = ("entity.visible", "entity.id", "entity.battle_id", "entity.count.true",
                 "entity.x", "entity.y", "entity.row", "entity.side", "entity.kind")
        self.entity_fields = arena.registry.view(arena.v.fields, names)
        self.future_pending = deque()
        self.track_targets = []
        self.track_masks = []
        self.mobile = []
        self.public_cycle = []
        self.last_play_count = np.zeros(arena.b, np.int32)
        self.refill_by = np.full(arena.b, -20, np.int32)

    @staticmethod
    def lanes_snapshot(arena):
        hp = arena.tower_hp().astype(np.float32)
        hp[arena.flips] = hp[arena.flips][:, [0, 2, 1, 3, 5, 4]]
        return np.column_stack((hp, arena.get("crowns") - arena.get("crowns_enemy"))).astype(np.float32)

    def record_terminal(self, arena, done):
        seats = done.repeat(2)
        self.terminal[seats] = self.lanes_snapshot(arena)[seats]

    def record(self, arena, source_rows):
        super().record(arena)
        self.lanes[-1] = self.lanes_snapshot(arena)
        self.record_entities(arena, source_rows[:, :MAX_ENTITY_TOKENS])
        self.record_cycle_visibility(arena)

    def record_cycle_visibility(self, arena):
        # Default crforge timeline 16.635.8 spaces refills by at most 20 ticks.
        # Schedule from public plays only. Shorter late-game cooldowns make this
        # deliberately conservative. A missing play in the history costs a full hand.
        n = arena.get("enemy_play_count").reshape(-1)
        tick = arena.get("tick").reshape(-1)
        age = arena.get("enemy_play_ticks")[:, 0]
        new = n - self.last_play_count
        self.refill_by = np.where(new > 1, tick + 4 * 20, np.where(
            new == 1, np.maximum(tick - age, self.refill_by + 20), self.refill_by))
        self.last_play_count[:] = n
        shown = (arena.get("enemy_play_flags")[:, :4] & arena.s.play_flags["card_shown"]) != 0
        clear = (tick > self.refill_by) & (shown | (np.arange(4) >= n[:, None])).all(-1)
        self.public_cycle.append(np.stack((clear, clear & (n >= 4)), -1))

    def record_entities(self, arena, selected):
        fields, true = self.entity_fields, arena.training_entities
        b, cap = arena.b, fields["entity.battle_id"].shape[1]
        live = ~arena.completed.repeat(2)
        visible = fields["entity.visible"].reshape(b, cap).astype(bool)
        order = np.argsort(~visible, axis=1, kind="stable")
        seat, game = arena.rows[:, None], arena.rows[:, None] // 2
        indices = selected.clip(min=0)
        slots = order[seat, indices]
        identity = fields["entity.battle_id"][game, slots]
        seat_id = fields["entity.id"].reshape(b, cap)[seat, slots]
        valid = (selected >= 0) & (seat_id >= 0) & live[:, None]
        count = arena.get("entity_count")
        if np.any(count[live] > visible.sum(1)[live]):
            raise ValueError("CR visible entity registry is shorter than the public observation")
        raw = arena.raw[:, arena.s.header_ints:].reshape(b, arena.s.max_entities, arena.s.entity_ints)
        # Check selected rows on the schema boundary, including after native truncation.
        for key in ("row", "x", "y", "kind", "side"):
            a = raw[seat, indices, arena.s.entity[key]]
            v = fields["entity." + key].reshape(b, cap)[seat, slots]
            if np.any(valid & (a != v)):
                raise ValueError(f"CR entity row mapping differs on {key}")
        flags = raw[seat, indices, arena.s.entity["flags"]]
        character, building = arena.entity_types(fields["entity.kind"].reshape(b, cap)[seat, slots], flags)
        self.mobile.append(valid & character & ~building)
        current_x = fields["entity.x"].reshape(b, cap)[seat, slots]
        current_y = fields["entity.y"].reshape(b, cap)[seat, slots]
        self.future_pending.append((identity.copy(), current_x, current_y, valid))

        horizon = AUX_HORIZONS[0]
        if len(self.future_pending) <= horizon:
            return
        old, x0, y0, valid = self.future_pending.popleft()
        present = true["entity.present"].astype(bool)
        games, rows = np.nonzero(present)
        battle = fields["entity.battle_id"]
        true_ids = (games.astype(np.int64) << 32) | battle[games, rows].astype(np.uint32)
        query = (game.astype(np.int64) << 32) | old.astype(np.uint32)
        order = true_ids.argsort()
        ordered = true_ids[order]
        if len(ordered):
            pos = np.searchsorted(ordered, query).clip(max=len(ordered) - 1)
            matched = ordered[pos] == query
            future_row = rows[order[pos]]
        else:
            matched = np.zeros_like(valid)
            future_row = np.zeros_like(old)

        def read(key):
            return true["entity." + key + ".true"][game, future_row]

        maximum = read("max_hp")
        hp = read("hp")
        living = matched & ((maximum <= 0) | ((read("flags") & arena.s.flags["alive"]) != 0))
        complete = present.sum(1) == fields["entity.count.true"].reshape(-1)
        complete &= present.sum(1) < cap
        support = valid & live[:, None] & (matched | complete[game])
        alive = support & living
        hp_support = alive & (maximum > 0) & (hp >= 0)
        # Convert both snapshots into the observation seat before taking a displacement.
        x1 = np.where(seat % 2 == 0, 18000 - read("x"), read("x"))
        y1 = np.where(seat % 2 == 1, 32000 - read("y"), read("y"))
        dx = (x1 - x0) * np.where(arena.flips[:, None], -1, 1) / 18000
        dy = (y1 - y0) / 32000
        labels = np.stack((living, hp / maximum.clip(min=1), dx, dy), -1)
        mask = np.stack((support, hp_support, alive, alive), -1)
        self.track_targets.append(np.where(mask, labels, 0).astype(np.float16))
        self.track_masks.append(mask)

    def targets(self, live):
        result = super().targets(live)
        time, seats = live.shape
        end = live.sum(0)
        current = np.stack(self.lanes)
        sequence = np.concatenate((current, self.terminal[None]), axis=0)
        t = np.arange(time)[:, None]
        future = []
        for horizon in AUX_HORIZONS:
            idx = np.minimum(t + horizon, end)
            idx = np.where(idx == end, time, idx)
            future.append(sequence[idx, np.arange(seats)] - current)
        shape = (time, seats, MAX_ENTITY_TOKENS, 4)
        tracked = np.zeros(shape, np.float16)
        valid = np.zeros(shape, bool)
        count = len(self.track_targets)
        if count:
            tracked[:count] = self.track_targets
            valid[:count] = self.track_masks
        return dict(result, aux_future_lanes=np.stack(future, axis=2),
                    aux_future_lanes_valid=np.broadcast_to(live[..., None], (time, seats, len(AUX_HORIZONS))),
                    aux_future_entity=tracked, aux_future_entity_valid=valid,
                    aux_entity_mobile=np.stack(self.mobile), aux_cycle_visibility=np.stack(self.public_cycle))



def card_auxiliary(logits, columns, classes, revealed, candidate_ids, active, *, metrics=None, easy=None):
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
            if easy is not None:
                for name, subset in (("easy", valid & easy), ("hard", valid & ~easy)):
                    metrics[f"aux_cycle_acc_{name}"] = MetricRatio((correct & subset).sum(), subset.sum())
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


def cycle_objective(error, valid, easy, weight):
    # Avoid changing the normalization when only a small positive weight remains.
    weights = torch.where(easy, weight, 1.) * valid
    return (error * weights).sum(), weights.sum()


def v5_auxiliary(prediction, targets, index, device, candidate_ids, active_cards, *, metrics,
                 train, spatial_pos_weights):
    def get(key):
        return to_device(targets[key][index], device)

    def reduce(name, error, valid=None):
        if valid is None:
            total = error.sum()
            support = torch.full((), error.numel(), device=error.device)
        else:
            valid = valid.expand_as(error)
            total = error.masked_fill(~valid, 0).sum()
            support = valid.sum()
        metrics[name] = MetricRatio(total.detach(), support)
        return total / support.clamp_min(1)

    resources, cards, cycle, towers, spatial, value, entity = prediction.aux
    expected = get("aux_resource_diff")
    resource_error = F.smooth_l1_loss(resources, expected[:, -resources.shape[-1]:], beta=.1, reduction="none")
    resource_valid = get("aux_resource_future_valid")
    resource_loss = reduce("aux_resource_loss", resource_error,
                           F.pad(resource_valid[:, None], (resources.shape[-1] - 1, 0), value=True))
    if resources.shape[-1] == 3:
        reduce("aux_elixir_mae", (resources[:, 0] - expected[:, 0]).abs() * 10)

    revealed = get("aux_enemy_revealed").long()
    # The revealed-token axis follows sorted public IDs, while the raw header need not.
    revealed = revealed.masked_fill(revealed == 0, torch.iinfo(revealed.dtype).max).sort(-1).values
    match = revealed[..., None] == candidate_ids
    merged = (cycle.transpose(1, 2) @ match.to(cycle.dtype)).transpose(1, 2)
    played = match.any(1)
    cycles = torch.where(played[..., None], merged, cards[..., 1:])
    card_logits = torch.cat((cards[..., :1], cycles), -1)
    columns = to_device(targets["enemy_deck_columns"][index[1]], device).long()
    classes = get("aux_enemy_cycle").long()
    clear, four = get("aux_cycle_visibility").unbind(-1)
    easy = four[:, None] | (clear[:, None] & played.gather(1, columns))
    deck_loss, cycle_error = card_auxiliary(card_logits, columns, classes, revealed, candidate_ids,
                                           active_cards, metrics=metrics, easy=easy)
    valid = classes >= 0
    if train.cycle_easy_weight == 1:
        cycle_loss = reduce("aux_cycle_loss", cycle_error, valid)
    else:
        total, mass = cycle_objective(cycle_error, valid, easy, train.cycle_easy_weight)
        metrics["aux_cycle_loss"] = MetricRatio(total.detach(), mass)
        cycle_loss = total / mass.masked_fill(mass == 0, 1)
    tower_error = F.smooth_l1_loss(towers, get("aux_future_lanes"), beta=.1, reduction="none")
    tower_loss = reduce("aux_tower_loss", tower_error, get("aux_future_lanes_valid")[..., None])

    bits = torch.arange(8, device=device)
    heat = ((get("aux_future_spatial")[..., None] >> bits) & 1).flatten(-2).float()
    spatial_error = F.binary_cross_entropy_with_logits(spatial, heat, pos_weight=spatial_pos_weights,
                                                       reduction="none").mean((1, 2))
    spatial_loss = reduce("aux_spatial_loss", spatial_error, get("aux_future_spatial_valid"))
    distill = reduce("aux_distill_loss",
                     F.binary_cross_entropy_with_logits(value, get("aux_privileged_win"), reduction="none"))
    # Packed entity labels are aligned by token index. Trimming drops only
    # columns whose supervision mask is already false for this batch.
    entity_index = (*index, slice(entity.shape[1]))
    entity_targets = to_device(targets["aux_future_entity"][entity_index], device).float()
    entity_valid = to_device(targets["aux_future_entity_valid"][entity_index], device)
    life = F.binary_cross_entropy_with_logits(entity[..., 0], entity_targets[..., 0], reduction="none")
    health = F.smooth_l1_loss(entity[..., 1].sigmoid(), entity_targets[..., 1], beta=.1, reduction="none")
    displacement = F.smooth_l1_loss(entity[..., 2:].tanh(), entity_targets[..., 2:], beta=.1, reduction="none")
    mobile = to_device(targets["aux_entity_mobile"][entity_index], device)
    mobile_valid = entity_valid & mobile[..., None]
    with torch.no_grad():
        reduce("aux_mobile_alive_loss", life, mobile_valid[..., 0])
        reduce("aux_mobile_hp_loss", health, mobile_valid[..., 1])
        if train.entity_displacement_scope == "legacy":
            reduce("aux_mobile_move_loss", displacement, mobile_valid[..., 2:])
    move_valid = mobile_valid if train.entity_displacement_scope == "mobile_characters" else entity_valid
    entity_loss = (reduce("aux_entity_alive_loss", life, entity_valid[..., 0])
                   + reduce("aux_entity_hp_loss", health, entity_valid[..., 1])
                   + reduce("aux_entity_move_loss", displacement, move_valid[..., 2:]))
    if train.entity_displacement_scope == "mobile_characters":
        metrics["aux_mobile_move_loss"] = metrics["aux_entity_move_loss"]
    w = LEAGUE_AUX_WEIGHTS
    return (w["resource_diff"] * resource_loss + w["enemy_deck"] * deck_loss + w["enemy_cycle"] * cycle_loss
            + w["future_lanes"] * tower_loss + w["future_spatial"] * spatial_loss
            + .025 * distill + .025 * entity_loss)
