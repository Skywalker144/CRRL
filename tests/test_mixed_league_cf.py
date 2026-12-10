"""Mixed matchmaking, private command values and production entry points."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from crrl import ROOT
from crrl.__main__ import main
from crrl.config import Config
from crrl.core.action_space import ActionTree
from crrl.core.league import MainMixture, MixedLeague, Opponent
from crrl.core.regularizers import command_value_loss, counterfactual_regret
from crrl.core.trainer import Trainer
from crrl.games.base import MatchResult
from crrl.profiles import load_profile
from crrl.provenance import load, read_json, write_json
from crrl.run import run, saved_state


@pytest.mark.parametrize("ratios", [(0.4, 0.35, 0.25), (0, 0.2, 0.8), (1, 0, 0)])
def test_exact_main_opponent_assignment(ratios):
    trainer = object.__new__(Trainer)
    trainer.rng = np.random.default_rng(87)
    roster = MainMixture((Opponent(Path("old"), 1.),), (Opponent(Path("challenger"), 1.),), ratios)
    for size in (100, 1, 17):
        assignment = np.full(2 * size, -1)
        counts = trainer.assign(np.arange(size), assignment, roster)
        pairs = assignment.reshape(-1, 2)
        assert (pairs.min(axis=1) == 0).all()
        np.testing.assert_array_equal(np.bincount(pairs.max(axis=1), minlength=3), counts)
        target = size * np.array(ratios)
        assert ((np.floor(target) <= counts) & (counts <= np.ceil(target))).all()
        if size == 100:
            np.testing.assert_array_equal(counts, target)


def test_invalid_mixture_configuration():
    cfg, _ = load_profile("configs/cr_xbow_league")
    for changes, error in ((dict(pfsp_ratio=-.1), "ratios"), (dict(exploiter_ratio=0), "ratios"),
                           (dict(active_opponents=1), "active_opponents")):
        with pytest.raises(ValueError, match=error):
            replace(cfg, selfplay=replace(cfg.selfplay, **changes)).validate()


def test_mixture_roundoff_never_reaches_a_disabled_group():
    class NearOne:
        def random(self):
            return np.nextafter(1., 0.)

        def shuffle(self, groups):
            pass

        def choice(self, size, count, *, p):
            return np.zeros(count, dtype=int)

    mixture = MainMixture((Opponent(Path("old"), 1.),), (), (0.4, 0.5999999999995, 0.0))
    labels, counts = mixture.draw(64, NearOne())
    assert set(labels) == {0, 1}
    np.testing.assert_array_equal(counts, [25, 39, 0])


def test_dormant_features_preserve_existing_run_identity(tmp_path):
    cfg, _ = load_profile("configs/cr_xbow_emagnet")
    stored = cfg.serializable()
    optional = {"selfplay_ratio", "pfsp_ratio", "exploiter_ratio", "cf_regret_weight"}
    assert optional <= stored["selfplay"].keys()
    write_json(tmp_path / "config.json", stored)
    write_json(tmp_path / "state.json", {"update": 7})
    assert Config.from_dict(stored) == cfg
    assert saved_state(tmp_path, cfg)["update"] == 7
    for settings in (dict(cf_regret_weight=.1), dict(league_mode="mixed_league")):
        enabled = replace(cfg, selfplay=replace(cfg.selfplay, **settings))
        payload = enabled.serializable()
        assert optional <= payload["selfplay"].keys() and Config.from_dict(payload) == enabled
        with pytest.raises(ValueError, match="configuration differs"):
            saved_state(tmp_path, enabled)
        del payload["selfplay"]["pfsp_ratio"]
        with pytest.raises(ValueError, match="Invalid fields"):
            Config.from_dict(payload)


@pytest.mark.parametrize("mode", ["mixed_league", "pfsp"])
def test_resume_validates_snapshot_retention_only_for_matchmaking(tmp_path, mode):
    base, _ = load_profile("configs/cr_xbow_emagnet")
    cfg = replace(base, selfplay=replace(base.selfplay, league_mode=mode),
                  run=replace(base.run, max_snapshots=32)).validate()
    write_json(tmp_path / "config.json", cfg.serializable())
    write_json(tmp_path / "state.json", {"update": 7})
    changed = replace(cfg, run=replace(cfg.run, max_snapshots=2))
    assert saved_state(tmp_path, cfg)["update"] == 7
    if mode == "mixed_league":
        with pytest.raises(ValueError, match="Effective configuration differs"):
            saved_state(tmp_path, changed)
    else:
        assert saved_state(tmp_path, changed)["update"] == 7


def test_all_command_restoring_gradient_and_private_q_fit():
    p = 1e-6
    logits = torch.tensor([[np.log1p(-p), np.log(p), 12.]], dtype=torch.float64, requires_grad=True)
    legal = torch.tensor([[True, True, False]])
    tree = ActionTree.from_logits(logits, legal)
    # The observed command is always zero. Command one has never occurred here.
    q = torch.tensor([[.2, .8, 1.]], dtype=torch.float64, requires_grad=True)
    anchor = torch.tensor([.4], requires_grad=True)
    tree.cmd.retain_grad()
    loss = counterfactual_regret(tree, q, beta=2)
    loss.backward()
    regret = (.8 - .2) * (1 - p)
    assert tree.cmd.grad[0, 1].item() == pytest.approx(-regret)
    np.testing.assert_allclose(logits.grad.numpy(), [[regret * (1-p), -regret * (1-p), 0]], atol=1e-12)
    assert q.grad is None
    command_value_loss(q, legal, torch.tensor([0]), torch.tensor([1.]), anchor).backward()
    assert q.grad[0, 0] < 0 and q.grad[0, 1] > 0 and q.grad[0, 2] == 0
    assert anchor.grad is None


def test_positive_regret_stops_at_neurd_ceiling():
    logits = torch.tensor([[9., 0., 100.]], requires_grad=True)
    tree = ActionTree.from_logits(logits, torch.tensor([[True, True, False]]))
    counterfactual_regret(tree, torch.tensor([[.9, .1, .99]]), beta=2).backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_forced_wait_keeps_critic_target_but_does_not_dilute_actor_regret():
    logits = torch.tensor([[0., 0.], [1., 2.]], requires_grad=True)
    legal = torch.tensor([[True, True], [True, False]])
    tree = ActionTree.from_logits(logits, legal)
    q = torch.tensor([[.2, .8], [.1, .9]], requires_grad=True)
    loss = counterfactual_regret(tree, q, beta=2, mask=legal[:, 1])
    torch.testing.assert_close(loss, counterfactual_regret(tree.at(slice(0, 1)), q[:1], beta=2))
    loss.backward()
    assert logits.grad[1].count_nonzero() == 0 and q.grad is None
    command_value_loss(q, legal, torch.zeros(2, dtype=torch.long), torch.ones(2), torch.ones(2)).backward()
    assert q.grad[1, 0] < 0 and q.grad[1, 1] == 0




def test_full_archive_and_role_specific_pfsp(tmp_path):
    cfg, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(cfg, run=replace(cfg.run, device="cpu"), selfplay=replace(
        cfg.selfplay, league_mode="mixed_league", active_opponents=2)).validate()
    from types import SimpleNamespace
    trainer = SimpleNamespace(config=cfg, rng=np.random.default_rng(9))
    league = MixedLeague(trainer, tmp_path, 1)
    league.state = dict(archive=["main/a", "main/b", "main/c", "main-exploiter/d"],
                        rates={"main": {}, "league-exploiter": {key: {"ema": float(key in "cd"), "games": 20}
                                                               for key in "abcd"}},
                        players={"main-exploiter": "active/e", "league-exploiter": "active/f"},
                        target="main/b")
    pool = league.opponents("league-exploiter")
    assert [o.file.name for o in pool] == list("abcd")
    assert pool[0].weight == pool[1].weight > pool[2].weight == pool[3].weight > 0
    mixture = league.opponents("main")
    assert [o.file.name for o in mixture.pfsp] == list("abc")
    assert [o.file.name for o in mixture.exploiters] == list("def")
    rng = np.random.default_rng(9)
    choices = [mixture.resident(2, rng) for _ in range(80)]
    assert all(len(m.pfsp) == len(m.exploiters) == 1 for m in choices)
    assert {m.pfsp[0].file.name for m in choices} == set("abc")
    assert {m.exploiters[0].file.name for m in choices} == set("def")
    assert league.opponents("main-exploiter") == (Opponent(tmp_path / "main/b", 1.),)


@pytest.mark.parametrize("folder", sorted((ROOT / "configs").glob("exp_*_selfplay")))
def test_experiment_and_profile_entry_points(folder, capsys):
    assert main(["experiment", "--config", str(folder), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert main(["check-config", "--config", str(folder)]) == 0
    assert json.loads(capsys.readouterr().out) == plan
    assert plan["shared_init"] and len(plan["groups"]) == 1
    assert plan["max_hours"] > 0 and plan["updates"] is None and plan["evaluation"]["pairs"] > 0
    for arm in plan["arms"]:
        assert main(["check-config", "--config", arm["profile"]]) == 0
        config = json.loads(capsys.readouterr().out)
        assert config == arm["config"]
        assert config["network"]["arch"] == "battlenet_v4"




@pytest.mark.gpu
@pytest.mark.native_cr
def test_private_q_cuda_mixed_rollout_and_public_deployment(tmp_path):
    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base, environment=replace(base.environment, games=1),
                  train=replace(base.train, minibatch=32, bf16=True, use_vtrace=True,
                                behavior_temperature=1.15),
                  selfplay=replace(base.selfplay, league_mode="mixed_league", cf_regret_weight=.1)).validate()
    assert run(cfg, tmp_path, 1, None) == 0
    s = read_json(tmp_path / "state.json")
    row = s["last_metric"]
    assert np.isfinite(row["command_value_loss"]) and row["command_value_loss"] > 0
    assert np.isfinite(row["cf_regret_loss"])
    assert row["selfplay_games"] + row["exploiter_games"] + row["pfsp_games"] >= cfg.environment.games
    checkpoint = load(tmp_path / s["active"]["main"])
    public = load(tmp_path / "latest.pt")
    assert all("command_value" not in n and "readout" not in n for n in public["model"])
    readout = "readout.2.weight"
    assert checkpoint["critic"][readout].abs().max() > 0
    from crrl.evaluation import match
    from crrl.games.cr.adapter import Adapter
    adapter = Adapter(cfg, "cuda")
    session = adapter.session(1, 91, training=True)
    try:
        public_obs = session.observe()
        train_obs = session.observe(training=True)
        assert not public_obs.private and train_obs.private
        assert not (public_obs.public.keys() & {"deal", "field", "resources", "privileged_feat"})
    finally:
        session.close()
    assert match(adapter, public, public, pairs=1, seed=91).games == 2
