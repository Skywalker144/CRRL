"""Ordering and padding invariants for shuffled and recurrent learner minibatches."""

from contextlib import closing
from dataclasses import replace
import json
import numpy as np
import pytest
import torch

from splab.games.base import Observation, RolloutFrames, frame_rows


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


@pytest.mark.native_lol
def test_frozen_roster_reuses_immutable_weights_across_resets(tmp_path, monkeypatch):
    from dataclasses import replace
    from splab.core import trainer as training
    from splab.core.league import Opponent
    from splab.profiles import load_profile
    from splab.provenance import save

    config, _ = load_profile("configs/checks/lol_smoke")
    trainer = training.Trainer(replace(config, run=replace(config.run, device="cpu"),
                                       selfplay=replace(config.selfplay, active_opponents=2)), tmp_path)
    a, b, c = (Opponent(tmp_path / f"{key}.pt", 1.) for key in "abc")
    for opponent in (a, b, c):
        save(opponent.file, trainer.policy())
    reads = []
    load = training.load

    def counted(path):
        reads.append(path)
        return load(path)

    monkeypatch.setattr(training, "load", counted)
    _, first = trainer.roster((a, b))
    trainer.reset("next-role", 42, None)
    _, second = trainer.roster((a, c))
    assert first[1] is second[1]
    trainer.roster((b,))
    assert reads == [a.file, b.file, c.file, b.file]


@pytest.mark.native_lol
def test_lol_persistent_rollouts_complete_games_and_render_dashboards(tmp_path):
    from dataclasses import replace
    from splab.plotting import plot_run
    from splab.profiles import load_profile
    from splab.provenance import read_json
    from splab.run import run

    base, _ = load_profile("configs/checks/lol_smoke")
    cfg = replace(base,
                  environment=replace(base.environment, games=8, limit=12.0),
                  train=replace(base.train, rollout_steps=64, bptt=32, minibatch=128, bf16=False),
                  selfplay=replace(base.selfplay, league_mode="mixed_league", generation_updates=2,
                                   snapshot_every=2, active_opponents=2),
                  run=replace(base.run, device="cpu", snapshot_every=3, eval_every=0, auto_plot=True)).validate()
    out = tmp_path / "lol_persist"
    assert run(cfg, out, 9, None) == 0
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    main_rows = [r for r in rows if r["phase"] == "main"]
    assert sum(r["episodes"] for r in main_rows) > 0, "LoL persistent streams must finish real duels"
    assert any("kill_rate" in r and "duration" in r and "cmd_move_share" in r for r in main_rows)
    assert all({"actor_value_bce", "env_steps_per_sec", "sgd_completion", "cond_entropy_move",
                "aux_belief_loss", "aux_hp_loss"} <= r.keys() for r in main_rows)
    plot_run(out)
    for name in ("training.png", "tactics.png", "league.png"):
        path = out / "plots" / name
        assert path.is_file() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert read_json(out / "state.json")["update"] == 9


@pytest.mark.native_cr
def test_compact_cr_learner_keeps_masked_policy_and_gradients():
    from splab.games.cr.adapter import Adapter
    from splab.profiles import load_profile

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
    from splab.games.cr.adapter import Adapter, tensors
    from splab.games.cr.battle import AUX_HORIZONS
    from splab.games.cr.targets import LEAGUE_AUX_WEIGHTS
    from splab.profiles import load_profile

    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base, run=replace(base.run, device="cpu"))
    adapter = Adapter(cfg, "cpu")
    model = adapter.model()
    heads = {"resource_diff", "enemy_cycle", "future_lanes", "future_spatial"}
    masks = {"resource_future_valid", "future_lanes_valid", "future_spatial_valid"}
    assert LEAGUE_AUX_WEIGHTS.keys() == heads
    assert dict(model.named_children()).keys() >= heads
    assert not any(name.startswith("enemy_next_") for name in model.state_dict())
    with closing(adapter.session(1, 73, training=True)) as session:
        observation = session.observe(training=True)
        pred = adapter.forward(model, tensors(observation.public, "cpu"), None, auxiliary=True)
        assert [tuple(value.shape) for value in pred.aux] == [
            (2, 3), (2, 8, 5), (2, len(AUX_HORIZONS), 5), (2, 6, 576),
        ]
        targets = session.target_collector.targets(np.ones((1, 2), dtype=bool))
        assert targets.keys() == {f"aux_{name}" for name in heads | masks}


@pytest.mark.native_cr
def test_cr_training_session_reset_matches_fresh_episode():
    from splab.games.cr.adapter import Adapter
    from splab.profiles import load_profile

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
    from splab.games.cr.actor import Packet

    data = {"events": np.arange(5 * 2 * 6 * 7, dtype=np.int16).reshape(5, 2, 6, 7),
            "cards": np.arange(5 * 8, dtype=np.int16).reshape(5, 8)}
    uniform = np.linspace(0, 1, 10, dtype=np.float32).reshape(5, 2)
    packet = Packet(data, uniform, 8, 8, torch.device("cuda"))
    packet.write(data, uniform)
    torch.cuda.synchronize()
    data = {"events": data["events"][:3, :, :2], "cards": data["cards"][:3]}
    packet.write(data, uniform[:3])
    ids = np.minimum(np.arange(8), 2)
    expected = np.pad(data["events"][ids], ((0, 0), (0, 0), (0, 6), (0, 0)))
    np.testing.assert_array_equal(packet.fields["events"].cpu().numpy(), expected)
    np.testing.assert_array_equal(packet.fields["cards"].cpu().numpy(), data["cards"][ids])
    np.testing.assert_array_equal(packet.uniforms.cpu().numpy(), np.pad(uniform[:3], ((0, 5), (0, 0))))


@pytest.mark.gpu
@pytest.mark.parametrize("inactive_prefix", (0, 1))
def test_frozen_policy_cache_preserves_float32_and_sample_order(inactive_prefix):
    from splab.core.action_space import ActionTree, Head
    from splab.core.frozen_cache import FrozenPolicyCache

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
    cache = FrozenPolicyCache(np.ones((1, 4), dtype=bool), 2, device)
    for selection in ([2, 0], [3, 1]):
        cache.add((0, selection), (tree.at(selection),))
    cache.flush()
    assert cache.storage[0][1].shape == (4, 2 - inactive_prefix, 3)
    assert cache.storage[0][1].dtype == np.float32
    selection = [1, 2]
    expected = tree.at(selection)
    actual, = cache.read((0, selection), expected)
    for left, right in ((actual.cmd, expected.cmd), (actual.heads[0].logits, expected.heads[0].logits)):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.native_cr
def test_cr_slot_kl_tail_reaches_rare_battlenet_logit():
    from splab.games.cr.adapter import Adapter, tensors
    from splab.profiles import load_profile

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

    policy = adapter.forward(model, public, None).policy
    active = policy.legal[0, 1:]
    assert int(active.sum()) >= 2
    slot = int(torch.nonzero(active)[0, 0])
    offset = torch.zeros(2, 4, 1)
    offset[0, slot, 0] = -100
    offset.requires_grad_()
    with model.slot_command.register_forward_hook(lambda _model, _args, output: output + offset):
        policy = adapter.forward(model, public, None).policy.at(slice(0, 1))

    assert torch.isfinite(policy.cmd[0, slot + 1]) and policy.cmd[0, slot + 1] < -80
    loss = adapter.prior(model, policy, policy.detach(), update=settings.prior_decay_updates)
    loss.backward()
    assert offset.grad[0, slot, 0].item() == pytest.approx(-settings.slot_kl_tail / int(active.sum()))


@pytest.mark.native_cr
def test_cr_rollout_metrics_and_dashboards(tmp_path):
    from dataclasses import replace
    from splab.plotting import plot_run
    from splab.profiles import load_profile
    from splab.run import run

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
