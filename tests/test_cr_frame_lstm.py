import importlib.util
import math
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrl import ROOT
from crrl.autoelo import run_autoelo
from crrl.config import Config, Environment, Network, Run, SelfPlay, Train
from crrl.core.frozen_cache import FrozenPolicyCache
from crrl.core.recurrent import EpisodeChunks, replay_frames
from crrl.core.trainer import Trainer
from crrl.evaluation import match
from crrl.experiment import experiment_plan
from crrl.games.base import MatchResult
from crrl.games.cr.actor import Actor, policy_step, sample_heads
from crrl.games.cr.adapter import Adapter, initial_frame_state, tensors
from crrl.provenance import load, read_json, save, write_json
from crrl.run import run


def settings(device="cuda", *, mode="frame_lstm", **kwargs):
    net = Network(64, 1, 2, arch="battlenet_v5", memory_mode=mode, enemy_elixir_input=False)
    if mode == "frame_lstm":
        net = replace(net, frame_hidden=64)
    parts = dict(environment=Environment(games=1, threads=1),
                 network=net, selfplay=SelfPlay(prior_mode="game_default"),
                 train=Train(auxiliary_weight=.35, cuda_graph=True, minibatch=128, critic_minibatch=128),
                 run=Run(device=device, snapshot_every=1))
    parts.update(kwargs)
    return Config(**parts).validate()


def test_frame_config_and_four_arm_plan(tmp_path):
    plan = experiment_plan(ROOT / "configs/exp_cr_xbow_v5_memory", work_dir=tmp_path)
    assert len(plan["groups"]) == len(plan["arms"]) == 4
    arms = [Config.from_dict(arm["config"]) for arm in plan["arms"]]
    baseline, recurrent = next(x for x in arms if x.network.arch == "battlenet_v4"), next(
        x for x in arms if x.network.memory_mode == "frame_lstm")
    # Sampler concurrency is a runtime setting, outside the deal and run identity.
    assert baseline.environment == replace(recurrent.environment, threads=baseline.environment.threads)
    assert recurrent.train.minibatch == baseline.train.minibatch
    assert recurrent.train.minibatch % recurrent.train.recurrent_chunk_len == 0
    assert Config.from_dict(recurrent.serializable()) == recurrent
    for cfg in (x for x in arms if x is not baseline and x is not recurrent):
        a, b = cfg.serializable(), recurrent.serializable()
        net = b["network"]
        del net["frame_hidden"]
        net["memory_mode"] = a["network"]["memory_mode"]
        assert a["network"]["enemy_elixir_input"] == (cfg.network.memory_mode == "stateless")
        net["enemy_elixir_input"] = a["network"]["enemy_elixir_input"]
        del b["train"]["recurrent_chunk_len"], b["train"]["recurrent_burn_in"]
        assert a == b
    bad = replace(recurrent, selfplay=replace(recurrent.selfplay, magnet_ema_interval="step"))
    with pytest.raises(ValueError, match="magnet_ema_interval = update"):
        bad.validate()
    with pytest.raises(ValueError, match="shorter than a chunk"):
        replace(recurrent, train=replace(recurrent.train, recurrent_burn_in=32)).validate()


def test_chunk_masks_and_burn_in_belong_to_each_seat():
    active = np.arange(8)[:, None] < np.array([8, 5, 0, 2])
    chunks = EpisodeChunks(active, 4, 2)
    ids = np.concatenate(list(chunks.batches(np.random.default_rng(6), 8)))
    times, seats, live = chunks.indices(ids)
    visited = np.zeros_like(active, dtype=int)
    np.add.at(visited, (times[live], seats[live]), 1)
    np.testing.assert_array_equal(visited, active)
    np.testing.assert_array_equal(seats, np.broadcast_to(seats[0], seats.shape))
    assert np.all(times < np.array([8, 5, 0, 2])[seats])
    _, _, burn = chunks.indices(ids, burn=True)
    assert not burn[:, chunks.starts[ids] == 0].any()
    assert burn[:, chunks.starts[ids] > 0].all()
    states = {t: torch.full((4, 2, 3), float(t)) for t in (0, 2, 4)}
    torch.testing.assert_close(chunks.state(states, ids, burn=True)[:, 0, 0],
                               torch.as_tensor((chunks.starts[ids] - 2).clip(min=0), dtype=torch.float32))


@pytest.mark.gpu
@pytest.mark.native_cr
@pytest.mark.parametrize("bf16", [False, True])
def test_step_graph_and_chunk_match_with_live_masks(bf16, monkeypatch):
    if not bf16:
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    base = settings()
    cfg = replace(base, environment=replace(base.environment, games=2), train=replace(base.train, bf16=bf16))
    # Batch-size-dependent BF16 rounding depends on both weights and initial
    # memory. Use the run's initialization seed independently of test order.
    with torch.random.fork_rng():
        torch.manual_seed(cfg.run.seed)
        check_step_and_chunk(cfg, bf16)


def check_step_and_chunk(cfg, bf16):
    adapter = Adapter(cfg, "cuda")
    model = adapter.model().to("cuda").eval()
    rng = np.random.default_rng(78)
    with closing(adapter.session(2, 92)) as arena, closing(Actor(model, "cuda", bf16=bf16)) as actor, torch.no_grad():
        model.slot[-1].weight.normal_(std=.06)
        model.wait[-1].weight.normal_(std=.06)
        # Observe after opening cooldown, with different nonzero states in each physical seat.
        for _ in range(31):
            arena.step(np.zeros((4, 2), np.int64))
        frames, expected, uniforms = [], [], []
        state = initial_frame_state(model, 4, "cuda").normal_(std=.1)
        start = state.clone()
        live = torch.as_tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 0, 1]],
                               dtype=torch.bool, device="cuda")
        for t in range(len(live)):
            z = arena.observe().public
            assert "events" not in z and "count" not in z and z["enemy_revealed"].shape == (4, 8)
            u = rng.random((4, 2), dtype=np.float32)
            step = policy_step(model, tensors(z, "cuda"), torch.from_numpy(u).cuda(), bf16, state)
            graph = actor(z, u, frame_state=state, padded_rows=4)
            for actual, want in zip(graph, step, strict=True):
                if actual is not None:
                    torch.testing.assert_close(actual, want, atol=0, rtol=0)
            state = torch.where(live[t, :, None, None], step[-1], state)
            expected.append((step[0], step[1], state))
            uniforms.append(torch.from_numpy(u).cuda())
            frames.append(z)
            arena.step(step[0].cpu().numpy())
        sequence = tensors({k: np.stack([x[k] for x in frames]) for k in frames[0]}, "cuda")
        pick = live.flatten().nonzero().flatten()
        out = adapter.forward_chunk(model, sequence, start, live, pick)
        cmd, pos = out.policy.cmd, out.policy.heads[0].logits[:, 1:]
        c, g = sample_heads(cmd, pos, torch.stack(uniforms)[live])
        actions = torch.stack((c, g.masked_fill(c == 0, 0)), -1)
        torch.testing.assert_close(actions, torch.stack([x[0] for x in expected])[live], atol=0, rtol=0)
        tol = .006 if bf16 else 2e-5
        logs = out.policy.selected(actions)[0]
        torch.testing.assert_close(logs, torch.stack([x[1] for x in expected])[live], atol=tol, rtol=0)
        torch.testing.assert_close(out.frame_state, torch.stack([x[2] for x in expected]), atol=tol, rtol=0)
        for t in range(1, len(live)):
            torch.testing.assert_close(out.frame_state[t][~live[t]], out.frame_state[t - 1][~live[t]],
                                       atol=0, rtol=0)
        # Graph padding uses its own temporary state even when a seat bank is a view.
        bank = state.clone()
        one = actor(frames[-1], rng.random((1, 2), dtype=np.float32), padded_rows=4,
                    seats=np.array([2]), frame_state=bank[2:3])
        assert one[-1].shape == (1, 2, 64)
        torch.testing.assert_close(bank, state, atol=0, rtol=0)
        packet = next(p for p in actor.packets.values() if p.frame_state is not None)
        assert not packet.frame_state[1:].count_nonzero()


@pytest.mark.gpu
@pytest.mark.native_cr
def test_spatial_layout_leaves_frame_memory_unchanged(monkeypatch):
    cfg = settings()
    adapter = Adapter(cfg, "cuda")
    with torch.random.fork_rng(), torch.no_grad(), closing(adapter.session(2, 92)) as arena:
        # Stress initializations where BF16 batch shape affects the recurrent state.
        for seed in (1, 10, 11, 15, 16):
            torch.manual_seed(seed)
            monkeypatch.setenv("CRRL_V5_SPATIAL_LAYOUT", "channels_last")
            original = adapter.model().cuda().eval()
            original.slot[-1].weight.normal_(std=.06)
            original.wait[-1].weight.normal_(std=.06)
            memory = initial_frame_state(original, 4, "cuda").normal_(std=.1)
            monkeypatch.setenv("CRRL_V5_SPATIAL_LAYOUT", "nchw")
            current = adapter.model().cuda().eval()
            current.load_state_dict(original.state_dict())
            obs = tensors(arena.observe().public, "cuda")
            live = torch.ones(4, 4, dtype=torch.bool, device="cuda")
            sequence = {k: x.expand(4, *x.shape) for k, x in obs.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                def states(model):
                    step = model(obs, frame_state=memory)[1]
                    return step, model.forward_chunk(sequence, memory, live)[1]

                torch.testing.assert_close(states(current), states(original), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.native_cr
def test_frozen_replay_cache_and_boundary_fallback(tmp_path, monkeypatch):
    from crrl.core.recurrent import RecurrentBatches

    cfg = settings()
    with closing(Trainer(cfg, tmp_path)) as trainer:
        rollout, _ = trainer.collect()
        old = trainer._rollout_learner
        reference = trainer.frozen()
        with torch.no_grad():
            width = reference.frame_hidden
            reference.frame_lstm.bias_ih_l0[2 * width:2 * width + 8].add_(.5)
            reference.memory_readouts.bias.normal_(std=.1)
            reference.wait[-1].weight.normal_(std=.05)
        rec = RecurrentBatches(trainer.adapter, rollout, cfg.train, old, (reference,))
        assert rec.cache.storage is not None
        ids = next(rec.batches(np.random.default_rng(42)))
        idx, _, _, _, cached = rec.predict(trainer.net, ids, auxiliary=False, command_features=False)

        def no_storage(self, logits):
            self.filling = False

        monkeypatch.setattr(FrozenPolicyCache, "_allocate", no_storage)
        fallback = RecurrentBatches(trainer.adapter, rollout, cfg.train, old, (reference,))
        assert fallback.cache.storage is None
        t = cfg.train.recurrent_chunk_len
        assert not torch.allclose(fallback.frozen[0][t], fallback.frozen[1][t])
        torch.testing.assert_close(fallback.frozen[0][t], rollout.frame_boundaries[t], atol=0, rtol=0)
        other_idx, _, _, _, recomputed = fallback.predict(trainer.net, ids, auxiliary=False, command_features=False)
        np.testing.assert_array_equal(idx, other_idx)
        for canon, trial in zip(cached, recomputed, strict=True):
            torch.testing.assert_close(canon.cmd, trial.cmd, atol=.008, rtol=0)
            torch.testing.assert_close(canon.heads[0].logits, trial.heads[0].logits, atol=.008, rtol=0)
        actions = torch.as_tensor(rollout.actions[idx], device="cuda")
        torch.testing.assert_close(cached[0].selected(actions)[0],
                                   torch.as_tensor(rollout.logp[idx], device="cuda"), atol=0, rtol=0)
        # A reference's policy depends on its hidden trajectory, even at the same public observation.
        probe = rollout.frames[t].public
        seats = np.flatnonzero(rollout.active[t])
        good, _ = trainer.adapter.replay_frame(reference, probe, seats, fallback.frozen[1][t][seats], policy=True)
        good_cmd = good.cmd.clone()
        stale, _ = trainer.adapter.replay_frame(reference, probe, seats, fallback.frozen[0][t][seats], policy=True)
        assert (good_cmd.exp() - stale.cmd.exp()).abs().max() > 1e-6
        with torch.no_grad():
            trainer.net.frame_lstm.bias_ih_l0[:trainer.net.frame_hidden].add_(.15)
        fallback.refresh(trainer.net)
        assert not torch.allclose(fallback.boundaries[t], rollout.frame_boundaries[t])


@pytest.mark.gpu
@pytest.mark.native_cr
def test_frame_ripo_vtrace_emagnet_burn_in_and_resume(tmp_path):
    base = settings()
    cfg = replace(base, train=replace(base.train, behavior_temperature=1.15, recurrent_burn_in=3, epochs=2,
                                      compact_learner_entities=True, cap_wait_mode="log_play",
                                      cap_wait_cost_per_second=.00012),
                  selfplay=replace(base.selfplay, surrogate="ripo", magnet_mode="emagnet_rev", magnet_alpha=.02))
    assert run(cfg, tmp_path, 1, None) == 0
    first = read_json(tmp_path/"state.json")
    expected = first["last_metric"]
    assert expected["frame_refreshes"] == 1 and expected["frame_cache_logits"]
    assert math.isfinite(expected["emagnet_kl"]) and expected["critic_sgd_steps"] > 0
    assert math.isfinite(expected["cap_wait_loss"])
    assert run(cfg, tmp_path, 2, None, resume=True) == 0
    second = read_json(tmp_path/"state.json")
    state = load(tmp_path/second["checkpoint"])
    assert second["update"] == 2
    assert state["privileged_critic"]["steps"] > expected["critic_sgd_steps"]
    assert not any("frame_boundaries" in key for key in state)


@pytest.mark.gpu
@pytest.mark.native_cr
@pytest.mark.parametrize("mode", ["mixed_league", "p2sro", "rnad_reward"])
def test_frame_role_resume_and_reward_reference(tmp_path, monkeypatch, mode):
    base = settings()
    rules = (dict(magnet_mode="rnad", rnad_mode="reward_transform", magnet_alpha=.02) if mode == "rnad_reward"
             else dict(league_mode=mode, pipeline_levels=1, pipeline_refresh_updates=1, pipeline_eval_pairs=1,
                       oracle_min_updates=2, oracle_max_updates=12))
    cfg = replace(base, train=replace(base.train, auxiliary_weight=0),
                  selfplay=replace(base.selfplay, **rules))
    if mode == "rnad_reward":
        with closing(Trainer(cfg, tmp_path)) as trainer:
            metrics = trainer.train()
            assert math.isfinite(metrics["policy_loss"]) and metrics["frame_cache_logits"]
        return
    monkeypatch.setattr(Trainer, "play", lambda *args: MatchResult(0, 2, 0))
    assert run(cfg, tmp_path, 1, None) == 0
    assert run(cfg, tmp_path, 2, None, resume=True) == 0
    journal = read_json(tmp_path / ("p2sro.json" if mode == "p2sro" else "state.json"))
    assert journal["update"] == 2
    paths = ([level["checkpoint"] for level in journal["levels"]] if mode == "p2sro"
             else journal["active"].values())
    trained = [load(tmp_path / path) for path in paths]
    assert all("frame_lstm.weight_hh_l0" in state["network"] for state in trained)
    assert sum(state["privileged_critic"]["steps"] > 0 for state in trained) == (
        1 if mode == "p2sro" else 2)


@pytest.mark.gpu
@pytest.mark.native_cr
def test_frame_cross_arch_autoelo_and_web_pause_reset(tmp_path):
    cfg = settings()
    old = replace(cfg, network=Network(64, 1, 2), train=Train(cuda_graph=True))
    variants = (("v4", old), ("stateless", settings(mode="stateless")),
                ("event", settings(mode="event_lstm")), ("frame", cfg))
    arms, paths = [], {}
    for name, policy in variants:
        output = tmp_path / name
        with closing(Trainer(policy, output)) as trainer:
            checkpoint = output / "checkpoints" / "update-00000000.pt"
            save(checkpoint, trainer.policy())
            save(output / "latest.pt", trainer.policy())
            write_json(output / "config.json", policy.serializable())
        arms.append(dict(name=name, config=policy.serializable(), run_dir=str(output)))
        paths[name] = checkpoint
    native = Adapter(cfg, "cuda")
    legacy = Adapter(old, "cuda")
    a = match(legacy, paths["v4"], paths["frame"], pairs=1, seed=32)
    b = match(native, paths["frame"], paths["v4"], pairs=1, seed=32)
    assert a == b.reversed()
    result = run_autoelo(tmp_path, dict(stride=1, neighbors=0, pairs=1, seed=32, temperature=1.,
                         prd_exploration_gamma=.4, prior_games=2., final_cross=True), plan={"arms": arms})
    matrix = np.asarray(result["final"]["win_rates"])
    assert matrix.shape == (4, 4) and matrix[0, 3] == a.score
    np.testing.assert_array_equal(matrix + matrix.T, np.ones((4, 4)))

    spec = importlib.util.spec_from_file_location("crrl_test_frame_web", ROOT / "web/cr/play_server.py")
    web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(web)
    with closing(Adapter(old, "cpu").session(1, 10)) as session:
        game = web.Match(session.arena, None, torch.device("cpu"), tmp_path)
        try:
            game.new_game({"opponent": "frame / latest.pt", "seed": 67, "paused": True})
            initial = game.frame_state.clone()
            assert initial.shape == (1, 2, 64) and not initial.count_nonzero()
            game.step()
            game.state()
            torch.testing.assert_close(game.frame_state, initial)
            game.control({"paused": False})
            game.step()
            progressed = game.frame_state
            assert progressed.count_nonzero()
            game.control({"paused": True})
            game.state()
            game.step()
            torch.testing.assert_close(game.frame_state, progressed)
            game.new_game({"opponent": "frame / latest.pt", "seed": 67, "paused": False})
            torch.testing.assert_close(game.frame_state, initial)
            game.step()
            torch.testing.assert_close(game.frame_state, progressed, atol=0, rtol=0)
            game.new_game({"opponent": "v4 / latest.pt", "seed": 67, "paused": True})
            assert game.frame_state is None
        finally:
            if game.arena is not session.arena:
                game.arena.close()
