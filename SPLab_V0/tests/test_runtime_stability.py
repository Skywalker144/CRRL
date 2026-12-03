"""Runtime residency, checkpoint rotation and CUDA graph replay."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from splab.config import SelfPlay
from splab.core.league import Opponent, OpponentPool
from splab.core.trainer import Trainer
from splab.evaluation import match
from splab.profiles import load_profile
from splab.provenance import load, read_json, save, write_json


@pytest.mark.parametrize("mode,snapshot_every", [("stratified_pfsp", 50), ("uniform_fsp", 10)])
def test_opponent_pool_roster_refresh_and_restore(tmp_path, mode, snapshot_every):
    cfg = replace(SelfPlay(), league_mode=mode, active_opponents=2, snapshot_every=snapshot_every)
    pool = OpponentPool(cfg, tmp_path)
    rng = np.random.default_rng(42)
    refresh_every = min(25, snapshot_every)
    assert pool.active(rng, update=0) == ()
    pool.publish(1, {})
    assert pool.active(rng, update=1) == (Opponent(tmp_path / pool.history[0], 1.0),)
    pool.publish(2, {})
    first = pool.active(rng, update=2)
    assert {opp.file.name for opp in first} == set(pool.history)
    key = first[0].file.name
    pool.record(key, 1.0)
    cached_rng = rng.bit_generator.state
    for update in range(3, 2 + refresh_every):
        if update < 12:
            pool.publish(update, {})
        cached = pool.active(rng, update=update)
        assert tuple(opp.file for opp in cached) == tuple(opp.file for opp in first)
    assert rng.bit_generator.state == cached_rng
    if mode == "stratified_pfsp":
        priorities = np.array([0.5 - 0.5 * cfg.pfsp_ema_alpha, 0.5]) ** cfg.pfsp_power + cfg.pfsp_epsilon
        assert [opp.weight for opp in cached] == pytest.approx(priorities / priorities.sum())
        assert cached[0].weight < first[0].weight
    else:
        assert [opp.weight for opp in cached] == [0.5, 0.5]

    # The boundary redraw consumes exactly the same RNG and applies the same weights as a fresh draw.
    fresh_rng = np.random.default_rng()
    fresh_rng.bit_generator.state = cached_rng
    refreshed = pool.active(rng, update=2 + refresh_every)
    assert refreshed == pool.active(fresh_rng)
    assert rng.bit_generator.state == fresh_rng.bit_generator.state != cached_rng
    fresh_sets = {frozenset(opp.file for opp in pool.active(fresh_rng)) for _ in range(8)}
    assert len(fresh_sets) > 1
    assert pool.active(rng, update=3 + refresh_every) == refreshed

    removed = refreshed[0].file.name
    pool.history.remove(removed)
    assert all(opp.file.name != removed for opp in pool.active(rng, update=3 + refresh_every))
    journal = tmp_path / "pool.json"
    write_json(journal, pool.state_dict())
    restored = OpponentPool(cfg, tmp_path)
    restored.restore(read_json(journal))
    assert restored.state_dict() == pool.state_dict()
    fresh_rng.bit_generator.state = rng.bit_generator.state
    assert pool.active(rng, update=4 + refresh_every) == restored.active(fresh_rng, update=4 + refresh_every)
    assert rng.bit_generator.state == fresh_rng.bit_generator.state


def test_pfsp_responds_to_regression_after_many_wins(tmp_path):
    cfg = SelfPlay(league_mode="stratified_pfsp", active_opponents=2, pfsp_ema_alpha=0.04)
    pool = OpponentPool(cfg, tmp_path)
    for update in (0, 1):
        pool.publish(update, {})
    old, unplayed = pool.history
    assert pool.win_rate(old) == pool.win_rate(unplayed) == 0.5
    for _ in range(1000):
        pool.record(old, 1.0)
    assert pool.win_rate(old) == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    before = pool.active(rng, update=1)[0].weight
    pool.record(old, 0.0)
    assert pool.win_rate(old) == pytest.approx(0.96)
    assert pool.active(rng, update=2)[0].weight > before
    for _ in range(24):
        pool.record(old, 0.0)
    assert pool.win_rate(old) == pytest.approx(0.36, abs=0.005)
    assert pool.active(rng, update=3)[0].weight > 0.5
    assert pool.state_dict()["rates"][old]["games"] == 1025


def test_fixed_slot_models_reload_weights_and_buffers_in_place(tmp_path, monkeypatch):
    from splab.core import trainer as training

    class Stateless:
        recurrent = False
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
            return {"game": "cr"}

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


@pytest.mark.native_lol
def test_persistent_duels_keep_previous_roster_resident(tmp_path, monkeypatch):
    from splab.core import trainer as training

    base, _ = load_profile("configs/checks/lol_smoke")
    cfg = replace(base, run=replace(base.run, device="cpu"),
                  environment=replace(base.environment, games=16, limit=12),
                  selfplay=replace(base.selfplay, active_opponents=2)).validate()
    with closing(Trainer(cfg, tmp_path)) as trainer:
        opponents = tuple(Opponent(tmp_path / f"opponent-{i}.pt", 0.5) for i in range(4))
        for opponent in opponents:
            save(opponent.file, trainer.policy())
        reads = []

        def counted(path):
            reads.append(path)
            return load(path)

        monkeypatch.setattr(training, "load", counted)
        trainer.collect(opponents[:2])
        previous = set(trainer._streams[trainer.scope].seat_opponents) - {None}
        assert previous == {opponent.file for opponent in opponents[:2]}
        trainer.collect(opponents[2:])
        trainer.collect(opponents[2:])
        assert previous <= set(trainer._streams[trainer.scope].seat_opponents)
        assert reads == [opponent.file for opponent in opponents]


@pytest.mark.native_cr
@pytest.mark.gpu
def test_cr_graph_slots_survive_checkpoint_rotation_and_evaluation(tmp_path, monkeypatch):
    from splab.games.cr.actor import policy_step

    assert torch.cuda.is_available(), "CUDA integration test requires a free device"
    monkeypatch.setenv("SPLAB_CR_PACKER", "native")
    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base, run=replace(base.run, device="cuda"),
                  selfplay=replace(base.selfplay, league_mode="stratified_pfsp", active_opponents=2),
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
                adapter.act(model, obs, None, trainer.generator).actions.cpu()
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
