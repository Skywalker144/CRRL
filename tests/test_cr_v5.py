import hashlib
import importlib.util
import math
from contextlib import ExitStack, closing
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrl import ROOT
from crrl.autoelo import run_autoelo
from crrl.config import Config, Environment, Network, Run, SelfPlay, Train
from crrl.core import returns
from crrl.core.trainer import Trainer
from crrl.evaluation import _cache_entrant, match
from crrl.games.base import RolloutFrames
from crrl.games.cr.actor import Actor, policy_step
from crrl.games.cr.adapter import Adapter, observation_contract, tensors
from crrl.games.cr.arena import V5_ENTITY, V5_TIMERS, v5_elixir_rate
from crrl.games.cr.battlenet_v5 import masked_spatial_statistics, rotate_2d
from crrl.games.cr.parallel import terminal_margin
from crrl.games.cr.privileged_critic import paired_values, two_hot
from crrl.games.cr.targets import V5Targets
from crrl.provenance import load, read_json, save, write_json
from crrl.run import run


def config(mode="stateless", **changes):
    base = Config(Environment(games=1, threads=1), Network(64, 1, 2, arch="battlenet_v5",
                  memory_mode=mode, enemy_elixir_input=False),
                  SelfPlay(prior_mode="game_default"), Train(auxiliary_weight=.35, cuda_graph=True,
                  minibatch=128, critic_minibatch=128), Run(snapshot_every=1))
    return replace(base, **changes).validate()


def test_v5_config_and_legacy_signature():
    old = Config(Environment(), Network(), SelfPlay(), Train(), Run())
    assert old.signature()["network"] == dict(width=256, layers=4, heads=8, auxiliary=True, arch="battlenet_v4")
    assert "critic_lr" not in old.serializable()["train"]
    assert Config.from_dict(old.serializable()) == old
    data = old.serializable()
    data["train"]["critic_lr"] = 1e-4
    with pytest.raises(ValueError, match="Invalid fields in train"):
        Config.from_dict(data)

    for mode in ("stateless", "event_lstm"):
        cfg = config(mode)
        inferred = replace(cfg, network=replace(cfg.network, enemy_elixir_input=None))
        assert inferred.serializable()["network"]["enemy_elixir_input"] == (mode == "stateless")
        assert Config.from_dict(cfg.serializable()) == cfg
    cfg = config("event_lstm")
    with pytest.raises(ValueError, match="requires enemy_elixir_input"):
        replace(cfg, network=replace(cfg.network, enemy_elixir_input=True)).validate()
    with pytest.raises(ValueError, match="frame_lstm requires enemy_elixir_input"):
        replace(cfg, network=replace(cfg.network, memory_mode="frame_lstm", enemy_elixir_input=True)).validate()
    data = cfg.serializable()
    del data["train"]["critic_epochs"]
    with pytest.raises(ValueError, match="Invalid fields in train"):
        Config.from_dict(data)


def test_policy_cache_fingerprints_entire_checkpoint(tmp_path):
    common = b"a" * (1024 * 1024)
    left, right = tmp_path / "left.pt", tmp_path / "right.pt"
    left.write_bytes(common + b"x")
    right.write_bytes(common + b"y")
    with ExitStack() as files:
        a, stream = _cache_entrant(left, files)
        b, _ = _cache_entrant(right, files)
        assert a == hashlib.sha256(common + b"x").hexdigest()
        assert b == hashlib.sha256(common + b"y").hexdigest()
        assert a != b and stream.tell() == 0


def test_two_hot_terminal_margin_and_vtrace():
    support = torch.linspace(-1, 1, 101)
    values = torch.tensor([-1., -.61, -.01, 0., .31, 1.])
    prob = two_hot(values, support)
    torch.testing.assert_close(prob.sum(-1), torch.ones_like(values))
    torch.testing.assert_close(prob @ support, values)
    torch.testing.assert_close(two_hot(-values, support), prob.flip(-1), atol=8e-6, rtol=0)
    assert torch.count_nonzero(prob[1]) == 2
    torch.testing.assert_close(prob[1, 19:21], torch.tensor([.5, .5]))
    torch.testing.assert_close(two_hot(torch.tensor([-5., 5.]), support).argmax(-1), torch.tensor([0, 100]))

    # The destroyed princess is excluded, while the lower living king counts.
    hp = np.array([[[300, 0, 800], [800, 700, 0]]])
    crowns = np.array([[1, 0]])
    scale = np.array([1000.])
    z = terminal_margin(hp, crowns, scale)
    np.testing.assert_allclose(z, [(2 - .4) / 7])
    np.testing.assert_array_equal(terminal_margin(hp[:, ::-1], crowns[:, ::-1], scale), -z)
    win, margin, _ = paired_values(tuple(np.array([[.2, .7], [.6, .1]]) for _ in range(3)))
    np.testing.assert_allclose(win.sum(-1), 1)
    np.testing.assert_allclose(margin.sum(-1), 0)
    reward = np.array([[0., 0.], [1., 0.]], np.float32)
    done = np.array([[False, False], [True, True]])
    log_pi = np.zeros_like(reward)
    log_mu = np.full_like(reward, np.log(2))
    result, _ = returns.vtrace_returns(np.vstack((win, [0., 0.])), reward, done, log_pi, log_mu, .5)
    # At terminal rho=.5. At t=0, the next value coefficient is .25 and the next target coefficient .25.
    np.testing.assert_allclose(result[1], .5 * win[1] + .5 * reward[1])
    np.testing.assert_allclose(result[0], .5 * win[0] + .25 * win[1] + .25 * result[1])
    np.testing.assert_allclose(result.sum(-1), 1)


def test_spatial_energy_uses_legal_support_and_rope_content():
    raw = torch.tensor([[1., 1., 100.], [1., 1., 1.], [9., 8., 7.], [9., 8., 7.]],
                       requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    logs, stats = masked_spatial_statistics(raw, mask)
    torch.testing.assert_close(stats[0], stats[1])
    torch.testing.assert_close(stats[2:, -1], torch.zeros(2))
    torch.testing.assert_close(stats[3], torch.zeros(3))
    assert logs[3, 0] == 0 and logs[0, 2] == -torch.inf
    stats.sum().backward()
    assert raw.grad.isfinite().all() and not torch.count_nonzero(raw.grad[~mask])

    x = torch.arange(32, dtype=torch.float32).reshape(1, 1, 1, 32)
    angle = torch.tensor([math.pi / 2] * 4 + [0] * 4)
    rotated = rotate_2d(x, angle.cos(), angle.sin())
    torch.testing.assert_close(rotated[..., 8:], x[..., 8:])
    torch.testing.assert_close(rotated[..., :2].flatten(), torch.tensor([-1., 0.]), atol=1e-6, rtol=0)
    torch.testing.assert_close(rotate_2d(rotated, angle.cos(), -angle.sin()), x)


@pytest.mark.native_cr
def test_v5_native_numpy_public_packet_and_private_geometry():
    cfg = config(run=Run(device="cpu"))
    adapter = Adapter(cfg, "cpu")
    with closing(adapter.session(1, 78, training=True)) as session:
        arena = session.arena
        arena.flips[:] = [True, False]
        raw = np.zeros((2, 103, len(V5_ENTITY) + len(V5_TIMERS)), np.int32)
        raw[..., 0] = 0
        raw[..., 1] = 1
        raw[..., 3] = np.arange(103)
        raw[:, -1, :2] = [-1, 2]
        raw[:, -1, len(V5_ENTITY) + 2] = 65000
        raw[:, 1, 1] = 4
        raw[:, 2, 9] = arena.s.flags["building"]
        counts = np.array([103, 98], np.int32)
        target = np.zeros(raw.shape[:2], bool)
        assert arena.native_packing
        native, nrows = arena.pack_v5(raw, counts, target, entity_rows=True)
        arena.native_packing = False
        python, prows = arena.pack_v5(raw, counts, target, entity_rows=True)
        np.testing.assert_array_equal(nrows, prows)
        for key in native:
            np.testing.assert_array_equal(native[key], python[key])
        np.testing.assert_array_equal(nrows[0, :3], [102, 2, 1])
        assert native["ent"][0, 0, 0] == 0 and native["ent"][0, 0, -1] == 1
        assert native["timers"][0, 0, 2] == 65000
        assert native["overflow"][0].sum() == 7

        # Compare both implementations across real transitions and a mirror in only one seat.
        for _ in range(45):
            arena.native_packing = True
            first = session.observe(training=True, defer_targets=True)
            arena.native_packing = False
            second = session.observe(training=True, defer_targets=True)
            for key in first.public:
                np.testing.assert_array_equal(first.public[key], second.public[key])
            for key in first.privileged:
                np.testing.assert_array_equal(first.privileged[key], second.privileged[key])
            assert not ({"id", "battle_id", "cards", "resources"} & first.public.keys())
            assert first.public["scalars"].shape[1] == 17
            orders = session.bot("ScriptedBot", None, np.array([1]))
            session.step(np.vstack(([0, 0], orders)))
        assert first.public["events"].shape == (2, 1, 64, 8)
        np.testing.assert_array_equal(v5_elixir_rate(np.array([28000, 14000, 9300])), [1, 2, 3])
        assert len(arena.v.buff_names) > 0
        assert len(arena.catalog.buff_matrix(arena.v.buff_names)) == len(arena.v.buff_names) + 1
        compact_config = replace(cfg, train=replace(cfg.train, compact_learner_entities=True))
        compact = Adapter(compact_config, "cpu")
        frames = RolloutFrames([second])
        times, seats = np.array([0, 0]), np.array([0, 1])
        small, _ = compact.rows(frames, times, seats, "cpu")
        assert small["ent"].shape[1] == small["timers"].shape[1] == 48
        net = adapter.model().eval()
        with torch.no_grad():
            full = adapter.forward_policy(net, tensors(second.public, "cpu"))
            short = compact.forward_policy(net, small)
        torch.testing.assert_close(short.cmd, full.cmd)
        torch.testing.assert_close(short.heads[0].logits, full.heads[0].logits)


def test_tower_targets_use_each_episodes_terminal_snapshot():
    collector = object.__new__(V5Targets)
    collector.lanes = np.zeros((3, 2, 7), np.float32)
    collector.lanes[:, :, 0] = [[.9, .8], [.8, .7], [.6, .6]]
    collector.terminal = np.zeros((2, 7), np.float32)
    collector.terminal[:, 0] = [.4, .2]
    collector.resources = np.zeros((3, 2, 2), np.float32)
    collector.spatial = np.zeros((3, 2, 6, 72), np.uint8)
    collector.cycles = collector.revealed = np.zeros((3, 2, 8), np.int16)
    collector.deck_columns = np.zeros((2, 8), np.int16)
    collector.track_targets = collector.track_masks = []
    live = np.array([[1, 1], [1, 1], [0, 1]], bool)
    result = collector.targets(live)
    np.testing.assert_allclose(result["aux_future_lanes"][0, :, 2, 0], [-.5, -.6])
    np.testing.assert_allclose(result["aux_future_lanes"][1, :, 0, 0], [-.4, -.5])
    np.testing.assert_array_equal(result["aux_future_lanes_valid"][2, :, 0], [False, True])
    assert not result["aux_future_entity_valid"].any()


@pytest.mark.gpu
@pytest.mark.native_cr
@pytest.mark.parametrize("mode", ["stateless", "event_lstm"])
def test_v5_eager_graph_public_actions(mode):
    cfg = config(mode)
    adapter = Adapter(cfg, "cuda")
    net = adapter.model().to("cuda").eval()
    with closing(adapter.session(1, 111)) as session, closing(Actor(net, "cuda")) as actor, torch.no_grad():
        rng = np.random.default_rng(23)
        for _ in range(2):
            for _ in range(50):
                session.step(session.bot("ScriptedBot", None, np.arange(2)))
            obs = session.observe().public
            u = rng.random((2, 2), dtype=np.float32)
            # Use the same batch shape in graph and eager execution.
            eager = policy_step(net, tensors(obs, "cuda"), torch.from_numpy(u).cuda())
            graph = actor(obs, u, padded_rows=2)
            torch.testing.assert_close(graph[0], eager[0], atol=0, rtol=0)
            torch.testing.assert_close(graph[1], eager[1], atol=1e-5, rtol=1e-5)
            assert graph[2:] == eager[2:] == (None, None)
        if mode == "event_lstm":
            lstm = net.event_lstm
            torch.testing.assert_close((lstm.bias_hh_l0 + lstm.bias_ih_l0)[64:128], torch.full((64,), 1.5).cuda())


@pytest.mark.gpu
@pytest.mark.native_cr
def test_critic_outlives_actor_kl_stop_with_tempering_and_cf(tmp_path):
    base = config()
    cfg = replace(base, train=replace(base.train, kl_limit=1e-12, lr=4e-4, epochs=2,
                                      behavior_temperature=1.15, shape_weight=.15),
                  selfplay=replace(base.selfplay, cf_regret_weight=.1)).validate()
    with closing(Trainer(cfg, tmp_path)) as trainer:
        metrics = trainer.train()
        assert metrics["kl_early_stopped"] == 1
        assert metrics["sgd_completion"] < 1
        assert metrics["critic_sgd_steps"] == cfg.train.critic_epochs * math.ceil(
            metrics["decisions"] / cfg.train.critic_minibatch)
        for key in ("command_value_loss", "cf_regret_loss", "aux_resource_loss", "aux_tower_loss",
                    "aux_cycle_loss", "aux_spatial_loss", "aux_distill_loss", "aux_entity_alive_loss",
                    "aux_entity_hp_loss", "aux_entity_move_loss", "critic_win_bce", "critic_margin_ce",
                    "critic_shape_ce"):
            assert math.isfinite(metrics[key])
        state = trainer.state()
        assert state["privileged_critic"]["optimizer"]["state"]
        assert not any("privileged" in name for name in state["policy"]["model"])
        with pytest.raises(ValueError, match="PrivilegedCritic"):
            trainer.restore({key: v for key, v in state.items() if key != "privileged_critic"})
        trainer.restore(state)
        assert trainer.privileged_steps == state["privileged_critic"]["steps"]
        assert trainer.privileged_rng.bit_generator.state == state["privileged_critic"]["rng"]
        capture = trainer._episode_session.target_collector
        assert np.isfinite(capture.terminal).all() and capture.terminal[:, :6].max() > 0


@pytest.mark.gpu
@pytest.mark.native_cr
@pytest.mark.parametrize("mode", ["mixed_league", "p2sro"])
def test_v5_role_and_oracle_resume(tmp_path, mode, monkeypatch):
    base = config()
    cfg = replace(base, train=replace(base.train, auxiliary_weight=0),
                  selfplay=replace(base.selfplay, league_mode=mode, pipeline_levels=1,
                                   pipeline_refresh_updates=1, pipeline_eval_pairs=1,
                                   oracle_min_updates=2, oracle_max_updates=12))
    # Exercise real rollout and optimizer state, with a fixed verdict for admission scheduling.
    from crrl.games.base import MatchResult
    monkeypatch.setattr(Trainer, "play", lambda *args: MatchResult(0, 2, 0))
    assert run(cfg, tmp_path, 1, None) == 0
    p2 = mode == "p2sro"
    journal = tmp_path / ("p2sro.json" if p2 else "state.json")
    first = read_json(journal)
    path = first["levels"][0]["checkpoint"] if p2 else first["active"]["main"]
    before = load(tmp_path / path)["privileged_critic"]
    assert before["steps"] > 0
    assert run(cfg, tmp_path, 2, None, resume=True) == 0
    after = read_json(journal)
    assert after["update"] == 2
    files = [level["checkpoint"] for level in after["levels"]] if p2 else list(after["active"].values())
    states = [load(tmp_path / name)["privileged_critic"] for name in files]
    assert max(state["steps"] for state in states) >= before["steps"]
    if p2:
        assert states[0]["steps"] > before["steps"]
    else:
        assert sum(state["steps"] > 0 for state in states) == 2


@pytest.mark.gpu
@pytest.mark.native_cr
def test_v4_v5_match_autoelo_and_web(tmp_path):
    cfg = config("event_lstm")
    legacy = replace(cfg, network=Network(64, 1, 2), train=Train(cuda_graph=True))
    paths, arms = [], []
    for name, profile in (("v4", legacy), ("v5", cfg)):
        output = tmp_path / name
        with closing(Trainer(profile, output)) as trainer:
            path = output / "checkpoints" / "update-00000000.pt"
            policy = trainer.policy()
            save(path, policy)
            save(output / "latest.pt", policy)
            write_json(output / "config.json", profile.serializable())
            paths.append(path)
            arms.append({"name": name, "config": profile.serializable(), "run_dir": str(output)})
    a, b = paths
    with torch.inference_mode():
        left = match(Adapter(legacy, "cuda"), a, b, pairs=1, seed=35)
        right = match(Adapter(cfg, "cuda"), b, a, pairs=1, seed=35)
    assert left == right.reversed()
    options = dict(stride=1, neighbors=0, pairs=1, seed=35, temperature=1.,
                   prd_exploration_gamma=.4, prior_games=2., final_cross=True)
    result = run_autoelo(tmp_path, options, plan={"arms": arms})
    assert result["final"]["win_rates"][0][1] == left.score

    spec = importlib.util.spec_from_file_location("crrl_v5_web_test", ROOT / "web/cr/play_server.py")
    play = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(play)
    with closing(Adapter(legacy, "cpu").session(1, 10)) as session:
        game = play.Match(session.arena, None, torch.device("cpu"), tmp_path)
        try:
            for name, version in (("v4", 4), ("v5", 5)):
                game.new_game({"opponent": f"{name} / latest.pt", "seed": 10})
                assert observation_contract(game.net)[0] == version
                game.step()
                assert 0 <= game.win <= 1
        finally:
            if game.arena is not session.arena:
                game.arena.close()
