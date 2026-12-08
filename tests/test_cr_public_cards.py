from contextlib import closing
from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from crrl.games.cr.adapter import Adapter
from crrl.games.cr.arena import DECISION_TICKS
from crrl.games.cr.targets import card_auxiliary
from test_cr_architectures import POOLS, config


def write_header(arena, key, row, value):
    arena.raw[row, arena.header[key]] = value


@pytest.mark.native_cr
@pytest.mark.parametrize("deck,pool", POOLS)
def test_native_numpy_public_card_parity_and_hidden_payload(deck, pool, monkeypatch):
    cfg = config()
    adapter = Adapter(replace(cfg, environment=replace(cfg.environment, deck=deck, pool=pool)), "cpu")
    monkeypatch.setenv("CRRL_CR_PACKER", "native")
    with closing(adapter.session(1, 731)) as native:
        monkeypatch.setenv("CRRL_CR_PACKER", "numpy")
        with closing(adapter.session(1, 731)) as reference:
            arenas = native.arena, reference.arena
            low, high = np.sort(native.arena.get("deck")[1, :2])
            shown = native.arena.s.play_flags["card_shown"]
            position = native.arena.s.play_flags["point_shown"]
            sequences = (
                (0, [], [], []),
                (2, [high, low], [shown | position, 0], [high]),
                (2, [high, low], [shown | position, shown | position], [high, low]),
                (5, [low, -1, -1, high, low], [shown, 0, 0, shown | position, shown], [high, low]),
                (6, [-1, low, -1, -1, high, low], [0, shown, 0, 0, shown | position, shown], [high, low]),
            )
            for step, (n, cards, flags, seen) in enumerate(sequences):
                for arena in arenas:
                    arena.flips[:] = [True, False]
                    assert arena.get("entity_count")[0] > 0
                    entity_offset = arena.s.header_ints
                    arena.raw[0, entity_offset + arena.s.entity["x"]] = 18000
                    arena.raw[0, entity_offset + arena.s.entity["y"]] = 32000
                    write_header(arena, "tick", 0, step * DECISION_TICKS)
                    write_header(arena, "enemy_play_count", 0, n)
                    write_header(arena, "enemy_play_card", 0, np.pad(cards, (0, 8 - n), constant_values=-1))
                    write_header(arena, "enemy_play_flags", 0, np.pad(flags, (0, 8 - n)))
                    write_header(arena, "enemy_play_x", 0, 18000)
                    write_header(arena, "enemy_play_y", 0, 32000)
                    write_header(arena, "enemy_seen", 0, np.pad(seen, (0, 8 - len(seen)), constant_values=-1))
                a, b = (arena.observe() for arena in arenas)
                for key, actual in a.items():
                    np.testing.assert_array_equal(actual, b[key], err_msg=key)
                np.testing.assert_array_equal(a["enemy_revealed"][0, :len(seen)], np.sort(seen) + 1)
                if step == 1:
                    assert a["events"][0, 1, 0, 0] == 0
                    assert a["enemy_gap"][0, 0] == 0
                if step == 2:
                    assert a["enemy_gap"][0, :2].tolist() == [1, 0]
                    assert a["events"][0, 1, :2, 2].tolist() == [0, 0]
                if step == 4:
                    assert a["enemy_gap"][0, :2].tolist() == [1, 4]
                    assert int(a["enemy_recent"][0, 0]).bit_count() == 2

            # Opponent referee truth can change without affecting seat 0 public arrays.
            before = native.arena.observe()
            write_header(native.arena, "hand_card", 1, -1)
            write_header(native.arena, "queue", 1, -1)
            write_header(native.arena, "deck", 1, -1)
            after = native.arena.observe()
            for key in before:
                np.testing.assert_array_equal(before[key][0], after[key][0], err_msg=key)


@pytest.mark.parametrize("k", (8, 29, 32, 38, 112))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_membership_calibration_cycle_mask_and_reduction(k, dtype):
    ids = torch.arange(1, 113)
    active = ids <= k
    columns = torch.arange(8).expand(4, -1)
    classes = torch.tensor([[0, 0, 0, 0, 1, 2, 3, 4], [0, 0, 0, -100, 1, 2, 3, 4],
                            [0, 0, -100, -100, 1, 2, 3, 4], [0, 0, 0, 0, 1, 2, 3, 4]])
    shown = torch.tensor([[0] * 8, [1, 2, 3, 4, 0, 0, 0, 0], [1, 2, 0, 0, 0, 0, 0, 0],
                          [1, 2, 3, 4, 5, 6, 7, 8]])
    logits = torch.zeros((4, 112, 6), dtype=dtype, requires_grad=True)
    metrics = {}
    loss, error = card_auxiliary(logits.float(), columns, classes, shown, ids, active, metrics=metrics)
    if k == 8:
        assert loss == 0
        assert metrics["aux_deck_loss"].support == 0
    else:
        probs = [8 / k, 4 / (k - 4), 6 / (k - 2)]
        entropy = [-p * math.log(p) - (1 - p) * math.log1p(-p) for p in probs]
        assert loss.item() == pytest.approx(sum(entropy) / len(entropy))
    assert (error[classes < 0] == 0).all()
    torch.testing.assert_close(error[classes >= 0], torch.full((29,), math.log(5)))
    assert metrics["aux_hand_acc"].numerator == metrics["aux_hand_acc"].support == 2
    assert metrics["aux_hand_acc_rev4"].support == 1
    parts = [{}, {}]
    for sl, part in zip((slice(0, 1), slice(1, None)), parts, strict=True):
        card_auxiliary(logits[sl].float(), columns[sl], classes[sl], shown[sl], ids, active, metrics=part)
    for key, full in metrics.items():
        assert sum(part[key].support for part in parts) == full.support
        torch.testing.assert_close(sum(part[key].numerator for part in parts), full.numerator)
    (loss + error.sum()).backward()
    assert logits.grad.isfinite().all()
    assert not logits.grad[3, :, 0].any()
    assert logits.grad[..., 1:].abs().sum() > 0
    assert (logits.grad[..., 0].abs().sum() == 0) == (k == 8)
    assert not logits.grad[:, k:].any()


def test_deck_accuracy_tracks_each_reveal_bucket():
    ids = torch.arange(1, 13)
    columns = torch.arange(4, 12).expand(6, -1)
    classes = torch.zeros_like(columns)
    revealed = torch.zeros_like(columns)
    logits = torch.zeros(6, 12, 6)
    for i, count in enumerate((0, 1, 2, 3, 4, 8)):
        revealed[i, :count] = ids[4:4 + count]
        if count < 4:
            logits[i, 4:8 + count, 0] = 10
    metrics = {}
    card_auxiliary(logits, columns, classes, revealed, ids, torch.ones_like(ids, dtype=torch.bool), metrics=metrics)
    expected = {"0": (0.5, 1), "1": (0.625, 1), "2": (0.75, 1), "3": (0.875, 1), "4p": (1.5, 2),
                "0_3": (2.75, 4), "4_7": (0.5, 1), "8_8": (1.0, 1)}
    for suffix, (numerator, support) in expected.items():
        ratio = metrics[f"aux_deck_acc_rev{suffix}"]
        assert ratio.numerator.item() == numerator
        assert ratio.support.item() == support


@pytest.mark.native_cr
def test_mirror_uses_the_native_footprint_anchor_in_both_seats():
    adapter = Adapter(config(), "cpu")
    with closing(adapter.session(4, 3)) as session:
        arena = session.arena
        tesla = arena.v.card_id("Tesla")
        for _ in range(100):
            native_mask = arena.v.masks[:, :, 1:2305].reshape(arena.b, 4, 32, 18)
            slots = np.argwhere((arena.get("hand_card") == tesla) & native_mask[:, :, 10, 8])
            if set(slots[:, 0] % 2) == {0, 1}:
                break
            arena.advance(np.zeros(arena.b, dtype=np.int64))
        else:
            pytest.fail("No playable Tesla in both seat orientations")
        arena.flips.fill(True)
        public = arena.observe()
        mask = np.unpackbits(public["mask"], axis=-1, bitorder="little").reshape(arena.b, 4, 32, 18)
        orders = np.zeros(arena.b, dtype=np.int64)
        rows, hand_slots = slots.T
        cols = 16 + 2 * (rows % 2) - 8
        assert mask[rows, hand_slots, 10, cols].all()
        assert not mask[rows, hand_slots, :, np.where(rows % 2, 0, 17)].any()
        orders[rows] = 1 + hand_slots * 576 + 10 * 18 + cols
        np.testing.assert_array_equal(arena.native_actions(orders)[rows], 1 + hand_slots * 576 + 10 * 18 + 8)
        arena.advance(orders)
        pending = arena.observe()
        for row in rows:
            card = pending["pending_card"][row] == tesla + 1
            expected = 1 - (9 if row % 2 == 0 else 8) / 18
            np.testing.assert_allclose(pending["pending_state"][row, card, 0], [expected], atol=5e-4)


@pytest.mark.native_cr
def test_refill_sentinels_and_mirrored_overflow_boundary():
    adapter = Adapter(config(), "cpu")
    with closing(adapter.session(1, 731)) as session:
        arena = session.arena
        hand = arena.get("hand_card")[0].copy()
        hand[[0, 3]] = -1
        write_header(arena, "hand_card", 0, hand)
        arena.flips[0] = True
        raw = arena.raw[:, arena.s.header_ints:].reshape(arena.b, arena.s.max_entities, arena.s.entity_ints)
        raw[0, :97] = raw[0, 0]
        raw[0, :97, arena.s.entity["x"]] = 1000
        raw[0, :97, arena.s.entity["y"]] = 2000
        raw[0, :97, arena.s.entity["side"]] = 0
        write_header(arena, "entity_count", 0, 97)
        arena.native_packing = True
        native = arena.observe()
        arena.native_packing = False
        reference = arena.observe()
        for key in native:
            np.testing.assert_array_equal(native[key], reference[key], err_msg=key)
        assert native["hand_to_deck"][0, [0, 3]].tolist() == [-1, -1]
        assert np.count_nonzero(native["own_deck_state"][0, :, 0]) == 2
        assert not native["mask"].reshape(2, 4, -1)[0, [0, 3]].any()
        assert native["overflow"][0, 0, 2, 17] == 1
        session.reset_episode(731, shaping=False)
        fresh = arena.observe()
        assert (fresh["hand_to_deck"] >= 0).all()
        assert not fresh["overflow"].any() and not fresh["enemy_revealed"].any()


@pytest.mark.native_cr
def test_real_miner_stays_hidden_until_revealed():
    cfg = config()
    adapter = Adapter(replace(cfg, environment=replace(cfg.environment, deck="miner-poison")), "cpu")
    with closing(adapter.session(4, 31)) as session:
        arena = session.arena
        miner = arena.v.card_id("Miner")
        actions = np.zeros(arena.b, dtype=np.int64)
        for _ in range(100):
            masks = arena.v.masks[:, :, 1:2305].reshape(arena.b, 4, 576)
            slots = np.argwhere((arena.get("hand_card") == miner) & masks.any(-1))
            if len(slots):
                break
            arena.advance(actions)
        else:
            pytest.fail("Miner never became playable")
        seat, slot = slots[0]
        viewer = seat ^ 1
        arena.flips[viewer] = True
        actions[seat] = 1 + slot * 576 + np.flatnonzero(masks[seat, slot])[-1]
        arena.advance(actions)
        actions.fill(0)
        hidden = False
        for _ in range(50):
            arena.native_packing = True
            native = arena.observe()
            arena.native_packing = False
            reference = arena.observe()
            for key in ("events", "count", "enemy_revealed", "enemy_gap", "enemy_recent"):
                np.testing.assert_array_equal(native[key], reference[key], err_msg=key)
            if native["count"][viewer, 1]:
                if not native["enemy_revealed"][viewer].any():
                    hidden = True
                    assert native["events"][viewer, 1, 0, 0] == 0
                else:
                    assert hidden
                    assert native["enemy_revealed"][viewer, 0] == miner + 1
                    assert native["enemy_gap"][viewer, 0] == 0
                    assert native["enemy_recent"][viewer, 0] == 8
                    break
            arena.advance(actions)
        else:
            pytest.fail("Miner never revealed")


def test_public_membership_overrides_saturated_and_masked_logits():
    ids = torch.arange(1, 113)
    columns = torch.arange(104, 112)[None].expand(2, -1)
    classes = torch.tensor([[0, 0, 0, 0, 1, 2, 3, 4]]).expand(2, -1)
    shown = ids[-8:].expand(2, -1).clone()
    shown[0, 0] = 0
    logits = torch.zeros((2, 112, 6))
    logits[0, :, 0] = 20
    logits[0, 104, 0] = 21
    logits[0, 105:, 0] = -torch.inf
    logits[1, :, 0] = torch.inf
    logits[..., 0, 1] = 30  # A nonmember with high conditional hand probability.
    logits[:, 104:108, 1] = 20
    logits.requires_grad_()
    metrics = {}
    loss, error = card_auxiliary(logits, columns, classes, shown, ids, ids > 0, metrics=metrics)
    (loss + error.sum()).backward()
    assert logits.grad.isfinite().all()
    assert not logits.grad[0, 105:, 0].any() and not logits.grad[1, :, 0].any()
    assert metrics["aux_deck_acc"].numerator == metrics["aux_deck_acc"].support == 2
    assert metrics["aux_hand_acc"].numerator == metrics["aux_hand_acc"].support == 2
