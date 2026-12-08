"""Ordering and padding invariants for shuffled CR learner minibatches."""

from contextlib import closing
from dataclasses import replace
import json
import numpy as np
import pytest
import torch

from crrl.games.base import Observation, RolloutFrames, frame_rows


def test_frame_rows_preserve_padded_time_seat_order():
    rng = np.random.default_rng(73)
    frames = RolloutFrames(Observation(
        {"fixed": rng.integers(8, size=(4, 2)), "events": rng.integers(8, size=(4, 2, width, 3))},
        {"critic": rng.normal(size=(4, 1)).astype(np.float32)},
    ) for width in (1, 7, 3))
    times = np.array([[2, 0, 2], [0, 2, 0]])
    seats = np.broadcast_to([1, 0, 3], times.shape)
    with pytest.raises(ValueError, match="fixed-width field events"):
        frame_rows(frames, times, seats, "cpu")
    public, private = frame_rows(frames, times, seats, "cpu", padded=("events", 2))
    assert public["events"].shape == (2, 3, 2, 3, 3)
    for i in np.ndindex(times.shape):
        frame, row = frames[times[i]], seats[i]
        source = frame.public["events"][row]
        padded = np.pad(source, ((0, 0), (0, 3 - source.shape[1]), (0, 0)))
        torch.testing.assert_close(public["events"][i], torch.from_numpy(padded))
        torch.testing.assert_close(public["fixed"][i], torch.from_numpy(frame.public["fixed"][row]))
        torch.testing.assert_close(private["critic"][i], torch.from_numpy(frame.private["critic"][row]))






@pytest.mark.native_cr
def test_compact_cr_learner_keeps_masked_policy_and_gradients():
    from crrl.games.cr.adapter import Adapter
    from crrl.profiles import load_profile

    cfg, _ = load_profile("configs/checks/cr_smoke")
    dense = Adapter(cfg, "cpu")
    compact = Adapter(replace(cfg, train=replace(cfg.train, compact_learner_entities=True)), "cpu")
    torch.manual_seed(47)
    model = dense.model()
    with closing(dense.session(2, 918)) as session:
        for _ in range(32):
            session.step(np.zeros((4, 2), dtype=np.int64))
        frame = session.observe()
    def rows(adapter):
        return adapter.rows([frame], np.zeros(4, dtype=int), np.arange(4), "cpu")[0]

    full, short = rows(dense), rows(compact)
    assert short["ent"].shape[1] < 48
    def evaluate(public):
        cmd, pos, value, mask, aux, shape = model(public, with_aux=True, with_shape=True)
        loss = (cmd[cmd.isfinite()].square().mean() + pos[pos.isfinite()].square().mean()
                + value.mean() + shape.mean() + sum(x.square().mean() for x in aux))
        model.zero_grad(set_to_none=True)
        loss.backward()
        return (cmd, pos, value, mask, *aux, shape), [p.grad for p in model.parameters()]

    before, grads = evaluate(full)
    after, short_grads = evaluate(short)
    prepared, prepared_grads = evaluate(model.prepare_inputs(short))
    torch.testing.assert_close(after, prepared, atol=0, rtol=0)
    torch.testing.assert_close(short_grads, prepared_grads, atol=0, rtol=0)
    torch.testing.assert_close(before, after, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(grads, short_grads, atol=3e-6, rtol=3e-5)
    # A sparse late ID still contributes to the grid beyond the 48 attention slots.
    frame.public["ent"][0, 65, 0] = 1
    sparse = rows(compact)["ent"]
    assert sparse.shape[1] >= 66 and sparse[0, 65, 0] == 1
    frame.public["ent"].fill(0)
    empty = rows(compact)
    assert empty["ent"].shape[1] > 0
    assert torch.isfinite(model(empty)[2]).all()


@pytest.mark.native_cr
def test_cr_battlenet_auxiliary_and_target_contract():
    from crrl.games.cr.adapter import Adapter, tensors
    from crrl.games.cr.battle import AUX_HORIZONS
    from crrl.games.cr.targets import LEAGUE_AUX_WEIGHTS
    from crrl.profiles import load_profile

    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base, run=replace(base.run, device="cpu"))
    adapter = Adapter(cfg, "cpu")
    model = adapter.model()
    heads = {"resource_diff", "enemy_deck", "enemy_cycle", "future_lanes", "future_spatial"}
    masks = {"resource_future_valid", "future_lanes_valid", "future_spatial_valid"}
    assert LEAGUE_AUX_WEIGHTS.keys() == heads
    assert dict(model.named_children()).keys() >= (heads - {"enemy_deck", "enemy_cycle"}) | {"card_key", "card_query"}
    assert not any(name.startswith("enemy_next_") for name in model.state_dict())
    with closing(adapter.session(1, 73, training=True)) as session:
        observation = session.observe(training=True)
        pred = adapter.forward(model, tensors(observation.public, "cpu"), auxiliary=True)
        assert [tuple(value.shape) for value in pred.aux] == [
            (2, 3), (2, 112, 6), (2, len(AUX_HORIZONS), 5), (2, 6, 576),
        ]
        targets = session.target_collector.targets(np.ones((1, 2), dtype=bool))
        assert targets.keys() == {"enemy_deck_columns"} | {
            f"aux_{name}" for name in (heads - {"enemy_deck"}) | masks | {"enemy_revealed"}
        }
        np.testing.assert_array_equal(targets["aux_enemy_revealed"], np.zeros((1, 2, 8)))


@pytest.mark.native_cr
def test_cr_training_session_reset_matches_fresh_episode():
    from crrl.games.cr.adapter import Adapter
    from crrl.profiles import load_profile

    cfg, _ = load_profile("configs/checks/cr_smoke")
    adapter = Adapter(cfg, "cpu")
    with closing(adapter.training_session(2, 73, shaping=True)) as session:
        arena = session.arena
        for _ in range(3):
            session.observe(training=True)
            session.step(np.zeros((4, 2), dtype=np.int64))
        session.reset_episode(91, shaping=False)
        assert session.arena is arena and session.previous is None and not session.done.any()
        with closing(adapter.session(2, 91, training=True, shaping=False)) as fresh:
            for _ in range(3):
                actual, expected = session.observe(training=True), fresh.observe(training=True)
                for key in expected.public:
                    np.testing.assert_array_equal(actual.public[key], expected.public[key])
                actions = np.zeros((4, 2), dtype=np.int64)
                actual, expected = session.step(actions), fresh.step(actions)
                for key in ("done", "score", "reward"):
                    np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
            live = np.ones((3, 4), dtype=bool)
            expected = fresh.target_collector.targets(live)
            for key, actual in session.target_collector.targets(live).items():
                np.testing.assert_array_equal(actual, expected[key])


@pytest.mark.gpu
def test_cr_actor_packet_replaces_padded_rows_and_history_tail():
    from crrl.games.cr.actor import Packet

    data = {"events": np.arange(5 * 2 * 6 * 7, dtype=np.int16).reshape(5, 2, 6, 7),
            "cards": np.arange(5 * 8, dtype=np.int16).reshape(5, 8)}
    uniform = np.linspace(0, 1, 10, dtype=np.float32).reshape(5, 2)
    packet = Packet(data, uniform, 8, 8, torch.device("cuda"))
    seats = np.array([4, 0, 2, 1, 3])
    packet.write(data, uniform, seats=seats)
    torch.cuda.synchronize()
    data = {"events": data["events"][:, :, :2], "cards": data["cards"]}
    packet.write(data, uniform[:3], seats=seats[:3])
    ids = seats[np.minimum(np.arange(8), 2)]
    expected = np.pad(data["events"][ids], ((0, 0), (0, 0), (0, 6), (0, 0)))
    np.testing.assert_array_equal(packet.fields["events"].cpu().numpy(), expected)
    np.testing.assert_array_equal(packet.fields["cards"].cpu().numpy(), data["cards"][ids])
    np.testing.assert_array_equal(packet.uniforms.cpu().numpy(), np.pad(uniform[:3], ((0, 5), (0, 0))))


def test_frozen_cache_budget_accounts_for_allocator_cap_and_minibatch(monkeypatch):
    from crrl.core.frozen_cache import device_cache_budget

    gib = 2**30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (12 * gib, 32 * gib))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda _: 20 / 32)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 2 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 18 * gib)
    assert device_cache_budget(torch.device("cuda"), 1024) == 10 * gib
    assert device_cache_budget(torch.device("cuda"), 2048) == 2 * gib


@pytest.mark.gpu
@pytest.mark.parametrize("inactive_prefix", (0, 1))
def test_frozen_policy_cache_preserves_float32_and_sample_order(inactive_prefix, monkeypatch):
    from crrl.core.action_space import ActionTree, Head
    from crrl.core import frozen_cache

    device = torch.device("cuda")
    rows = torch.arange(4, device=device)
    cmd = torch.stack((-rows * 0.00013, rows * 0.0213), -1)
    legal = torch.ones_like(cmd, dtype=torch.bool)
    active = legal.clone()
    active[:, :inactive_prefix] = False
    mask = legal[..., None].expand(4, 2, 3).clone()
    mask[::2, :, -1] = False
    tree = ActionTree.from_logits(cmd, legal, Head(cmd[..., None] * rows[:, None, None] +
                                                 torch.arange(3, device=device), active, mask,
                                                 inactive_prefix=inactive_prefix))
    def read(budget):
        monkeypatch.setattr(frozen_cache, "device_cache_budget", lambda *_: budget)
        cache = frozen_cache.FrozenPolicyCache(np.ones((1, 4), dtype=bool), 2, device)
        for selection in ([2, 0], [3, 1]):
            cache.add((0, selection), (tree.at(selection),))
        cache.flush()
        assert cache.storage[0][1].shape == (4, 2 - inactive_prefix, 3)
        assert (cache.staging is None) == bool(budget)
        selection = [1, 2]
        expected = tree.at(selection)
        actual, = cache.read((0, selection), expected)
        for left, right in ((actual.cmd, expected.cmd), (actual.heads[0].logits, expected.heads[0].logits)):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        return actual.cmd, actual.heads[0].logits

    torch.testing.assert_close(read(0), read(2**20), rtol=0, atol=0)


@pytest.mark.native_cr
def test_cr_slot_kl_tail_reaches_rare_battlenet_logit(monkeypatch):
    from crrl.core.action_space import ActionTree
    from crrl.games.cr.adapter import Adapter, tensors
    from crrl.profiles import load_profile

    base, _ = load_profile("configs/checks/cr_smoke")
    settings = replace(base.selfplay, prior_mode="game_default", prior_decay_updates=10, slot_kl_tail=0.0015)
    cfg = replace(base, run=replace(base.run, device="cpu"), selfplay=settings).validate()
    adapter = Adapter(cfg, "cpu")
    model = adapter.model().eval().requires_grad_(False)
    adapter.prepare_update(model, settings.prior_decay_updates)
    assert model.slot_floor.item() == 0
    with closing(adapter.session(1, 73)) as session:
        for _ in range(32):
            session.step(np.zeros((2, 2), dtype=np.int32))
        public = tensors(session.observe().public, "cpu")

    policy = adapter.forward(model, public).policy
    active = policy.legal[0, 1:]
    assert int(active.sum()) >= 2
    slot = int(torch.nonzero(active)[0, 0])
    offset = torch.zeros(2, 4, 1)
    offset[0, slot, 0] = -100
    offset.requires_grad_()
    with model.slot_command.register_forward_hook(lambda _model, _args, output: output + offset):
        policy = adapter.forward(model, public).policy.at(slice(0, 1))

    assert torch.isfinite(policy.cmd[0, slot + 1]) and policy.cmd[0, slot + 1] < -80
    def unused(_tree):
        pytest.fail("The zero-coefficient placement prior should not be computed")
    monkeypatch.setattr(ActionTree, "uniforms", unused)
    loss = adapter.prior(model, policy, policy.detach(), update=settings.prior_decay_updates)
    slots = policy.cmd[0, 1:][policy.legal[0, 1:]]
    expected = settings.slot_kl_tail * (-slots.log_softmax(-1).mean() - np.log(len(slots)))
    torch.testing.assert_close(loss, expected, rtol=0, atol=1e-8)
    loss.backward()
    assert offset.grad[0, slot, 0].item() == pytest.approx(-settings.slot_kl_tail / int(active.sum()))


@pytest.mark.native_cr
def test_cr_rollout_metrics_and_dashboards(tmp_path):
    from dataclasses import replace
    from crrl.plotting import plot_run
    from crrl.profiles import load_profile
    from crrl.run import run

    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base,
                  environment=replace(base.environment, games=2, threads=2),
                  train=replace(base.train, minibatch=32, bf16=False, cuda_graph=False),
                  selfplay=replace(base.selfplay, league_mode="mixed_league", generation_updates=2,
                                   snapshot_every=2, active_opponents=2),
                  run=replace(base.run, device="cpu", snapshot_every=1, eval_every=0, auto_plot=True)).validate()
    out = tmp_path / "cr_metrics"
    assert run(cfg, out, 2, None) == 0
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    first = rows[0]
    assert first["episodes"] == 2
    assert {"active_wait", "elixir8_fraction", "at_cap", "draw_rate", "env_steps_per_sec",
            "cond_entropy_cmd", "norm_entropy_pos", "match_duration_s", "card_plays", "sgd_completion"} <= first.keys()
    assert len(first["card_plays"]) == 8
    assert 0 <= first["norm_entropy_pos"] <= 1
    plot_run(out)
    for name in ("training.png", "tactics.png", "league.png"):
        path = out / "plots" / name
        assert path.is_file() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_native_mask_packing_matches_strided_numpy():
    from crrl.games.cr import _packing

    rng = np.random.default_rng(91)
    # Non-contiguous simulator rows, including an empty slot and a single edge bit.
    raw = rng.integers(0, 2, (8, 4, 32, 21), dtype=np.uint8)[..., 1:19]
    raw[:, 1] = 0
    raw[:, 1, 31, 17] = 1
    raw[:, 2] = 0
    flips = np.repeat([False, True], 4)
    snapped = rng.integers(2, size=(8, 4)).astype(bool)
    snapped[-2:, 1] = True
    packed, playable = _packing.masks(raw, flips, snapped)
    expected = raw.copy()
    for b in np.flatnonzero(flips):
        for slot in range(4):
            shift = (1 if b % 2 else -1) * snapped[b, slot]
            expected[b, slot] = np.roll(raw[b, slot, :, ::-1], shift, axis=-1)
    np.testing.assert_array_equal(playable, expected.any(axis=(2, 3)))
    np.testing.assert_array_equal(packed, np.packbits(expected.reshape(8, 4, 576), axis=-1, bitorder="little"))
    for invalid in (raw.view(np.int8), raw[:, :3], raw[..., ::-1]):
        with pytest.raises(ValueError):
            _packing.masks(invalid, flips, snapped)


def test_native_unit_targets_match_numpy_power_and_heat():
    from types import SimpleNamespace
    from crrl.games.cr import _packing
    from crrl.games.cr.targets import LeagueTargets

    rng = np.random.default_rng(9)
    target = LeagueTargets.__new__(LeagueTargets)
    target.role = np.array([-1, 1, 0, 2], dtype=np.int8)
    target.cost = np.array([1.7, .45, 3., 1.33], dtype=np.float32)
    keys = ("present", "kind", "side", "flags", "row", "hp", "max_hp", "x", "y")
    bounds = [(0, 2), (1, 4), (-1, 3), (0, 4), (-1, 4), (-5, 9500), (0, 7000), (-1000, 19001), (-1000, 33001)]
    source = [rng.integers(lo, hi, (5, 256), dtype=np.int32)[:, ::2] for lo, hi in bounds]
    # Two co-located live buildings at the board corner, including zero max HP.
    for field, value in zip(source, (1, 2, 0, 2, 2, 5, 0, 18000, 32000), strict=True):
        field[0, :2] = value
    fields = {"entity.present" if k == "present" else f"entity.{k}.true": v for k, v in zip(keys, source)}
    arena = SimpleNamespace(b=10, flips=rng.integers(2, size=10).astype(bool), training_entities=fields,
                            s=SimpleNamespace(kinds={"character": 1, "building": 2}, flags={"alive": 2}))
    for flip in (arena.flips, ~arena.flips):
        arena.flips = flip
        expected = target.numpy_unit_targets(arena)
        actual = _packing.unit_targets(tuple(source), flip, target.cost, target.role, 1, 2, 2)
        for ref, got in zip(expected, actual, strict=True):
            assert got.dtype == ref.dtype
            np.testing.assert_array_equal(got, ref)
    source[4][0, 0] = len(target.role)
    with pytest.raises(ValueError, match="vocabulary"):
        _packing.unit_targets(tuple(source), flip, target.cost, target.role, 1, 2, 2)
    with pytest.raises(ValueError, match="layout"):
        _packing.unit_targets(tuple(source), flip[:-1], target.cost, target.role, 1, 2, 2)


@pytest.mark.native_cr
def test_paired_native_openings_and_worker_counts_agree():
    from crrl.games.cr.adapter import Adapter
    from crrl.games.cr.parallel import OpeningPlan, opening_plan
    from crrl.profiles import load_profile

    cfg, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(cfg, environment=replace(cfg.environment, deck="classic6", threads=1))
    a = Adapter(cfg, "cpu")
    b = Adapter(replace(cfg, environment=replace(cfg.environment, threads=4)), "cpu")
    opening = opening_plan(a, 3, 93)
    both = OpeningPlan(opening.seeds * 2, opening.decks * 2)
    with closing(a.session(3, 93, opening=opening)) as old, closing(b.session(6, 93, opening=both)) as merged:
        merged.check_paired_opening()
        for _ in range(50):
            public = old.observe().public
            for k, value in merged.observe().public.items():
                np.testing.assert_array_equal(value, np.concatenate((public[k], public[k])), err_msg=k)
            orders = old.bot("ScriptedBot", public, np.arange(6))
            small = old.step(orders)
            large = merged.step(np.tile(orders, (2, 1)))
            np.testing.assert_array_equal(large.done, np.tile(small.done, 2))
            np.testing.assert_array_equal(large.score, np.tile(small.score, 2))
        merged.reset_episode(93, shaping=False, opening=both)
        merged.check_paired_opening()


@pytest.mark.native_cr
def test_compiled_packing_matches_numpy_through_rollout(tmp_path, monkeypatch):
    from crrl.core.trainer import Trainer
    from crrl.profiles import load_profile

    cfg, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(cfg, environment=replace(cfg.environment, games=1),
                  train=replace(cfg.train, shape_weight=.15, auxiliary_weight=.1),
                  run=replace(cfg.run, device="cpu"))
    batches = []
    for backend in ("numpy", "native"):
        monkeypatch.setenv("CRRL_CR_PACKER", backend)
        with closing(Trainer(cfg, tmp_path / backend)) as trainer:
            batch, aux = trainer.collect()
            batches.append((batch, aux))
    (old, old_aux), (new, new_aux) = batches
    for key in ("actions", "logp", "values", "advantage", "targets", "shape_targets", "done", "active", "scores"):
        np.testing.assert_array_equal(getattr(new, key), getattr(old, key), err_msg=key)
    for key in old_aux:
        np.testing.assert_array_equal(new_aux[key], old_aux[key], err_msg=key)
    for original, compiled in zip(old.frames, new.frames, strict=True):
        for key in original.public:
            np.testing.assert_array_equal(compiled.public[key], original.public[key], err_msg=key)
