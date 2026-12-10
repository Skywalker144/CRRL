"""Runtime residency, checkpoint rotation and CUDA graph replay."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from crrl.config import SelfPlay
from crrl.core.league import Opponent, OpponentPool, resident_roster
from crrl.core.trainer import Trainer
from crrl.evaluation import match
from crrl.profiles import load_profile
from crrl.provenance import load, read_json, save, write_json


@pytest.mark.parametrize("mode", ["pfsp", "uniform_fsp"])
def test_full_distribution_and_bounded_residency(tmp_path, mode):
    cfg = replace(SelfPlay(), league_mode=mode, active_opponents=4)
    pool = OpponentPool(cfg, tmp_path)
    assert pool.distribution() == ()
    for update in range(33):
        pool.publish(update, {})
    scores = np.linspace(1, 0, 33)
    pool.rates = {key: dict(ema=score, games=100) for key, score in zip(pool.history, scores)}
    distribution = pool.distribution()
    weights = (1 - scores) ** cfg.pfsp_power + cfg.pfsp_epsilon if mode == "pfsp" else np.ones_like(scores)
    np.testing.assert_allclose([o.weight for o in distribution], weights / weights.sum())
    rng = np.random.default_rng(42)
    index = {o.file: i for i, o in enumerate(distribution)}
    sampled = np.zeros(len(index))
    trials = 12000
    for _ in range(trials):
        roster = resident_roster(distribution, 4, rng)
        assert len(roster) <= 4 and sum(o.weight for o in roster) == 1
        for o in roster:
            sampled[index[o.file]] += o.weight
    np.testing.assert_allclose(sampled / trials, weights / weights.sum(), atol=0.003)
    journal = tmp_path / "pool.json"
    write_json(journal, pool.state_dict())
    restored = OpponentPool(cfg, tmp_path)
    restored.restore(read_json(journal))
    assert restored.distribution() == distribution


def test_pfsp_responds_to_regression_after_many_wins(tmp_path):
    cfg = SelfPlay(league_mode="pfsp", active_opponents=2, pfsp_ema_alpha=0.04)
    pool = OpponentPool(cfg, tmp_path)
    for update in (0, 1):
        pool.publish(update, {})
    old, unplayed = pool.history
    assert pool.win_rate(old) == pool.win_rate(unplayed) == 0.5
    for _ in range(1000):
        pool.record(old, 1.0)
    assert pool.win_rate(old) == pytest.approx(1.0)
    before = pool.distribution()[0].weight
    pool.record(old, 0.0)
    assert pool.win_rate(old) == pytest.approx(0.96)
    assert pool.distribution()[0].weight > before
    for _ in range(24):
        pool.record(old, 0.0)
    assert pool.win_rate(old) == pytest.approx(0.36, abs=0.005)
    assert pool.distribution()[0].weight > 0.5
    assert pool.state_dict()["rates"][old]["games"] == 1025


def test_pfsp_normalizes_large_finite_epsilon(tmp_path):
    pool = OpponentPool(SelfPlay(league_mode="pfsp", pfsp_epsilon=1e308), tmp_path)
    pool.history = ["a.pt", "b.pt", "c.pt"]
    np.testing.assert_allclose([o.weight for o in pool.distribution()], [1 / 3] * 3)


def test_pfsp_adaptive_ratio_warmup_and_bounds(tmp_path):
    cfg = SelfPlay(league_mode="pfsp", historical_ratio=0.35, pfsp_adaptive=True, pfsp_epsilon=0.05)
    pool = OpponentPool(cfg, tmp_path)
    assert pool.historical_ratio() == 0
    pool.history = ["a.pt", "b.pt"]
    assert pool.historical_ratio() == cfg.historical_ratio
    pool.rates = {"a.pt": dict(ema=0.3, games=32), "b.pt": dict(ema=0.7, games=32)}
    expected = (0.54 * 0.3 + 0.14 * 0.7) / 0.68
    assert pool.weighted_score(pool.distribution()) == pytest.approx(expected)
    assert pool.historical_ratio() == pytest.approx(0.35 + 0.75 * (0.55 - expected))
    assert pool.historical_ratio(0.4) > pool.historical_ratio(0.55) > pool.historical_ratio(0.6)
    for score, bound in ((0.0, cfg.historical_ratio_max), (1.0, cfg.historical_ratio_min)):
        for observed in pool.rates.values():
            observed["ema"] = score
        assert pool.historical_ratio() == bound
    pool.config = replace(cfg, pfsp_adaptive=False)
    assert pool.historical_ratio() == cfg.historical_ratio


def test_pfsp_forgets_only_recorded_opponents_without_completed_games(tmp_path):
    pool = OpponentPool(SelfPlay(league_mode="pfsp", pfsp_forget_rate=0.1), tmp_path)
    pool.history = ["won.pt", "lost.pt", "even.pt", "played.pt", "unseen.pt"]
    pool.rates = {key: dict(ema=score, games=7) for key, score in
                  zip(pool.history[:4], (0.9, 0.1, 0.5, 0.8), strict=True)}
    pool.record("played.pt", 0.0)
    played = pool.rates["played.pt"].copy()
    for _ in range(3):
        pool.forget_unplayed({"played.pt"})
    assert pool.rates["won.pt"] == pytest.approx(dict(ema=0.5 + 0.4 * 0.9**3, games=7))
    assert pool.rates["lost.pt"] == pytest.approx(dict(ema=0.5 - 0.4 * 0.9**3, games=7))
    assert pool.rates["even.pt"] == dict(ema=0.5, games=7)
    assert pool.rates["played.pt"] == played
    assert "unseen.pt" not in pool.rates


def test_fixed_slot_models_reload_weights_and_buffers_in_place(tmp_path, monkeypatch):
    from crrl.core import trainer as training

    class Stateless:
        device = torch.device("cpu")

        def __init__(self, config):
            self.config = config
            self.clears = []

        def model(self):
            model = nn.Linear(1, 1)
            model.register_buffer("slot_floor", torch.zeros(()))
            return model

        def critic(self):
            return None

        def identity(self):
            return dict(model=self.model_identity(), deck=self.config.environment.deck, pool=self.config.environment.pool)

        def model_identity(self):
            return {"test": 1}

        def clear_actors(self, keep):
            self.clears.append(keep)

    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base, run=replace(base.run, device="cpu"), train=replace(base.train, cuda_graph=True),
                  selfplay=replace(base.selfplay, active_opponents=2))
    adapter = Stateless(cfg)
    with closing(Trainer(cfg, tmp_path, adapter)) as trainer, torch.no_grad():
        trainer._fixed_slots = True
        adapter.clears.clear()
        opponents = []
        for index in range(5):
            trainer.ema.weight.fill_(index)
            trainer.ema.slot_floor.fill_(index / 10)
            path = tmp_path / f"opponent-{index}.pt"
            save(path, trainer.policy())
            opponents.append(Opponent(path, 0.5))

        reads = []

        def counted(path):
            reads.append(path)
            return load(path)

        monkeypatch.setattr(training, "load", counted)
        trainer.net.train()
        identities = addresses = None
        for update, indices in enumerate(((0, 1), (2, 0), (3, 2), (4, 3), (0, 4))):
            trainer.net.weight.fill_(-update)
            trainer.net.slot_floor.fill_(update / 20)
            requested = tuple(opponents[i] for i in indices)
            roster, models = trainer.roster(requested)
            assert roster == requested
            assert models[0] is not trainer.net
            assert models[0].weight.item() == -update
            assert models[0].slot_floor.item() == pytest.approx(update / 20)
            for model, index in zip(models[1:], indices, strict=True):
                assert model.weight.item() == index
                assert model.slot_floor.item() == pytest.approx(index / 10)
            assert all(not model.training and not model.weight.requires_grad for model in models)
            current_ids = {id(model) for model in models}
            current_addresses = {model.weight.data_ptr() for model in models}
            if identities is None:
                identities, addresses = current_ids, current_addresses
            assert len(current_ids) == 3 and current_ids == identities
            assert current_addresses == addresses
        assert reads == [opp.file for opp in [*opponents, opponents[0]]]
        assert adapter.clears == []
    assert adapter.clears == [set()]
    assert trainer._rollout_learner is None
    assert trainer._opponent_slots == []




@pytest.mark.native_cr
@pytest.mark.gpu
def test_cr_graph_slots_survive_checkpoint_rotation_and_evaluation(tmp_path, monkeypatch):
    from crrl.games.cr.actor import policy_step

    assert torch.cuda.is_available(), "CUDA integration test requires a free device"
    monkeypatch.setenv("CRRL_CR_PACKER", "native")
    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base, run=replace(base.run, device="cuda"),
                  selfplay=replace(base.selfplay, league_mode="pfsp", active_opponents=2),
                  train=replace(base.train, cuda_graph=True, bf16=True, minibatch=256)).validate()
    with closing(Trainer(cfg, tmp_path)) as trainer:
        adapter = trainer.adapter
        opponents = []
        for index in range(5):
            trainer.ema.value.bias.fill_(index / 4)
            path = tmp_path / f"opponent-{index}.pt"
            save(path, trainer.policy())
            opponents.append(Opponent(path, 0.5))

        with closing(adapter.session(4, 123)) as session:
            obs = session.observe().public
        uniforms = np.random.default_rng(124).random((8, 2), dtype=np.float32)
        # Warm up both opponent slots even if the small rollout draws just one of them.
        with torch.no_grad():
            _, models = trainer.roster(opponents[:2])
            for model in models:
                adapter.act(model, obs, trainer.generator).actions.cpu()
            old_model = models[0]
            replaced_slot = models[1]
            actor = adapter._actors[replaced_slot]
            before = tuple(x.cpu() for x in actor(obs, uniforms))
            key = next(iter(actor.packets))
            graph = actor.packets[key].graph
            padded = {**obs, "events": np.pad(obs["events"], ((0, 0), (0, 0), (0, 16), (0, 0)))}
            for x in actor(padded, uniforms):
                x.cpu()
            assert len(actor.packets) == 2
            assert all(packet.graph.pool() == actor.pool for packet in actor.packets.values())

        actor_ids = {id(a) for a in adapter._actors.values()}
        assert len(actor_ids) == 3
        for update in range(12):
            roster = (opponents[(update + 2) % 5], opponents[(update + 1) % 5])
            metrics = trainer.train(roster)
            assert metrics["update"] == update + 1
            assert len(adapter._actors) <= 3
            assert {id(a) for a in adapter._actors.values()} == actor_ids
            assert trainer.net not in adapter._actors and trainer._rollout_learner is old_model
            if update == 0:
                with torch.no_grad():
                    assert trainer._slot_paths[0] == roster[0].file
                    assert actor.packets[key].graph is graph
                    eager = trainer.frozen()
                    eager.load_state_dict(load(roster[0].file)["model"])
                    for public in (obs, padded, obs):
                        replay = tuple(x.cpu() for x in actor(public, uniforms))
                        fields = {name: torch.as_tensor(value, device=adapter.device)
                                  for name, value in public.items()}
                        expected = policy_step(eager, fields, torch.as_tensor(uniforms, device=adapter.device))
                        torch.testing.assert_close(replay, tuple(x.cpu() for x in expected))
                    assert not torch.allclose(replay[2], before[2])
            if update == 5:
                assert match(adapter, opponents[0].file, opponents[2].file, pairs=1, seed=125).games == 2
                assert len(adapter._actors) <= 3
                assert {id(a) for a in adapter._actors.values()} == actor_ids
        assert actor.packets[key].graph is graph
        torch.cuda.synchronize(adapter.device)


def test_cr_cap_wait_exposure_and_expected_loss():
    from crrl.core.regularizers import cap_wait_penalty
    from crrl.games.cr.parallel import cap_wait_step

    streak = np.zeros(2)
    for step in range(5):
        streak, exposure = cap_wait_step(streak, np.array([True, True]), np.array([True, False]), 1.)
        np.testing.assert_array_equal(exposure, [0.25 if step == 4 else 0, 0])
    streak, exposure = cap_wait_step(streak, np.array([True, True]), np.array([False, True]), 1.)
    np.testing.assert_array_equal(streak, [0, 0.25])
    np.testing.assert_array_equal(exposure, [0.25, 0])
    _, exposure = cap_wait_step(np.array([1., 1.]), np.array([False, True]), np.ones(2, bool), 1.125)
    np.testing.assert_array_equal(exposure, [0., 0.125])
    logit = torch.tensor(0., requires_grad=True)
    loss = cap_wait_penalty(torch.nn.functional.logsigmoid(logit), torch.tensor(.25), .0004)
    loss.backward()
    assert loss.item() == pytest.approx(0.0002)
    assert logit.grad.item() == pytest.approx(0.0001)


@pytest.mark.native_cr
def test_native_cap_wait_resets_on_play_and_episode_boundary():
    from crrl.games.cr.adapter import Adapter

    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base, train=replace(base.train, cap_wait_cost_per_second=.0004))
    with closing(Adapter(cfg, "cpu").session(1, 731, training=True, shaping=False)) as session:
        actions = np.zeros((2, 2), dtype=np.int64)
        for _ in range(150):
            exposure = session.step(actions).cap_wait_exposure
            if exposure[0] > 0:
                break
        else:
            pytest.fail("Opening failed to reach the elixir cap")
        assert exposure[0] == .25
        legal = np.unpackbits(session.observe().public["mask"][0], bitorder="little")
        slot, cell = divmod(np.flatnonzero(legal)[0], 576)
        actions[0] = (slot + 1, cell)
        assert session.step(actions).cap_wait_exposure[0] == .25
        assert session.cap_duration[0] == 0
        actions.fill(0)
        assert session.step(actions).cap_wait_exposure[0] == 0
        for _ in range(1300):
            if session.step(actions).done[0]:
                break
        else:
            pytest.fail("Native battle never ended")
        assert not session.cap_duration.any()
        assert not session.step(actions).cap_wait_exposure.any()
        session.reset_episode(12, shaping=False)
        assert not session.done.any() and not session.cap_duration.any()


@pytest.mark.native_cr
def test_cap_diagnostics_and_wait_cost_use_the_same_integer_threshold():
    from crrl.games.cr.adapter import Adapter

    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base, train=replace(base.train, cap_wait_cost_per_second=.0004, cap_wait_grace_seconds=0))
    with closing(Adapter(cfg, "cpu").session(1, 731, training=True)) as session:
        actions = np.zeros((2, 2), dtype=np.int64)
        arena = session.arena
        for _ in range(32):
            session.step(actions)
        assert arena.v.masks[0, :, 1:2305].any(axis=-1).all()
        arena.raw[:, arena.s.header["elixir"][0]] = [99890, 99900]
        arena.raw[:, arena.s.header["elixir_reserved"][0]] = 0
        obs = session.observe(training=True, defer_targets=True)
        assert obs.public["scalars"][0, 1] == obs.public["scalars"][1, 1]
        np.testing.assert_array_equal(obs.at_cap, [False, True])
        np.testing.assert_array_equal(session.step(actions).cap_wait_exposure, [0, .25])


def test_training_metrics_use_selection_and_exact_support():
    from crrl.core.trainer import reduce_minibatch_metrics

    scalar = ("choice_count", "anchor_kl", "magnet_loss", "policy_loss", "value_bce")
    ratios = ("aux_hand_acc_rev4", "aux_cycle_acc_rev8", "empty")
    fields = (scalar, ratios)
    batches = [
        torch.tensor([1, 0.03, 0.02, 0.2, 1., 1, 1, 1, 2, 0, 0]),
        torch.tensor([0, 0, 0, 0, 1., 0, 0, 0, 0, 0, 0]),
        torch.tensor([3, 0.01, 0.06, 0.4, 1., 1, 3, 5, 6, 0, 0]),
    ]
    split, count = reduce_minibatch_metrics([4, 32, 4], [fields] * 3, batches)
    joined, joined_count = reduce_minibatch_metrics(
        [40], [fields], [torch.tensor([4, .015, .05, .35, 1., 2, 4, 6, 8, 0, 0])])
    assert count == joined_count == 4
    assert split == pytest.approx(joined)
    assert "empty" not in joined


@pytest.mark.parametrize("mode", ["window_rev", "mix_rev"])
def test_magnet_journal_failure_preserves_committed_checkpoint(tmp_path, mode):
    from crrl.core.magnets import Magnet

    cfg = SelfPlay(magnet_mode=mode, magnet_warmup=0, magnet_lag=1, snapshot_every=1, mix_fractions=(0.5,))
    trainer = object.__new__(Trainer)
    trainer.folder = tmp_path
    trainer._stale_magnets = set()
    trainer._retired_scopes = set()
    model = nn.Linear(1, 1)
    make = lambda: nn.Linear(1, 1)
    folder = tmp_path / "magnets" / "learner"
    trainer.magnet = magnet = Magnet(cfg, folder, make)
    for update in range(3):
        magnet.begin(model, update)
    journal = tmp_path / "state.json"
    write_json(journal, magnet.state_dict())
    trainer.checkpoint_committed()
    before = set(magnet.history.values())
    for update in range(3, 7):
        magnet.begin(model, update)
    assert before - set(magnet.history.values())

    def commit(write):
        write(journal, magnet.state_dict())
        trainer.checkpoint_committed()

    def abort(*_):
        raise OSError("before atomic rename")

    with pytest.raises(OSError, match="before atomic rename"):
        commit(abort)
    Magnet(cfg, folder, make).restore(read_json(journal))
    commit(write_json)
    Magnet(cfg, folder, make).restore(read_json(journal))
    assert {path.name for path in folder.glob("*.pt")} == set(magnet.history.values())


