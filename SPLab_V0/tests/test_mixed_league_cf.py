"""Mixed matchmaking, private command values and production entry points."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from splab import ROOT
from splab.__main__ import main
from splab.config import Config
from splab.core.action_space import ActionTree
from splab.core.league import MainMixture, MixedLeague, Opponent
from splab.core.regularizers import command_value_loss, counterfactual_regret
from splab.core.trainer import Trainer
from splab.games.base import MatchResult
from splab.profiles import load_profile
from splab.provenance import load, read_json, write_json
from splab.run import run, saved_state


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
    cfg, _ = load_profile("configs/lol_aatrox_league")
    for changes, error in ((dict(pfsp_ratio=-.1), "ratios"), (dict(exploiter_ratio=0), "ratios"),
                           (dict(active_opponents=1), "active_opponents"),
                           (dict(search_mode="sm_mcts"), "model-free")):
        with pytest.raises(ValueError, match=error):
            replace(cfg, selfplay=replace(cfg.selfplay, **changes)).validate()


def test_dormant_features_preserve_existing_run_identity(tmp_path):
    cfg, _ = load_profile("configs/lol_aatrox_emagnet")
    stored = cfg.serializable()
    optional = {"selfplay_ratio", "pfsp_ratio", "exploiter_ratio", "cf_regret_weight"}
    assert optional.isdisjoint(stored["selfplay"])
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


@pytest.mark.native_lol
def test_league_admission_and_atomic_replay(tmp_path, monkeypatch):
    base, _ = load_profile("configs/checks/lol_smoke")
    cfg = replace(base, run=replace(base.run, device="cpu", max_snapshots=2), selfplay=replace(
        base.selfplay, league_mode="mixed_league", generation_updates=1, snapshot_every=1,
        cf_regret_weight=.1, magnet_mode="window_rev", magnet_lag=1, admission_threshold=.75)).validate()

    def verdict(_, candidate, opponent, pairs, seed):
        assert opponent.is_file() and pairs == 1
        return MatchResult(1, 1, 0) if candidate.parent.name == "main-exploiter" else MatchResult(0, 2, 0)

    monkeypatch.setattr(Trainer, "play", verdict)
    assert run(cfg, tmp_path, 2, None) == 0
    journal = tmp_path / "state.json"
    previous = read_json(journal)
    pinned = previous["target"]
    assert pinned != previous["players"]["main"]
    assert previous["admissions"][0]["admitted"] and previous["admissions"][0]["score"] == .75
    assert previous["admissions"][0]["file"] in previous["archive"]
    pre_crash = {}

    def interrupt(path, data):
        if path == journal:
            pre_crash["player"] = load(tmp_path / data["active"]["main-exploiter"])
            pre_crash["admission"] = data["admissions"][-1]
            pre_crash["loss"] = data["last_metric"]["loss"]
            raise RuntimeError("power cut before pointer replacement")
        write_json(path, data)

    with monkeypatch.context() as patch:
        patch.setattr("splab.run.write_json", interrupt)
        with pytest.raises(RuntimeError, match="power cut"):
            run(cfg, tmp_path, 3, None, resume=True)
    assert read_json(journal) == previous
    partial = tmp_path / "active/.main-abcdef.pt.interrupted.tmp"
    partial.write_bytes(b"partial checkpoint")

    def after_commit(*_):
        raise RuntimeError("power cut before report publication")

    with monkeypatch.context() as patch:
        patch.setattr(MixedLeague, "cleanup", after_commit)
        with pytest.raises(RuntimeError, match="before report"):
            run(cfg, tmp_path, 3, None, resume=True)
    assert read_json(journal)["update"] == 3
    assert not partial.exists()
    assert run(cfg, tmp_path, 3, None, resume=True) == 0
    committed = read_json(journal)
    assert committed["last_metric"]["loss"] == pre_crash["loss"]
    assert committed["admissions"][-1] == pre_crash["admission"]
    assert not committed["admissions"][-1]["admitted"]
    assert committed["target"] == previous["players"]["main"]
    assert committed["generation"] == 1 and committed["phase"] == "main"
    main_model = load(tmp_path / committed["target"])["model"]
    fresh = load(tmp_path / committed["active"]["main-exploiter"])
    scratch = load(tmp_path / committed["active"]["league-exploiter"])
    for name, value in fresh["network"].items():
        torch.testing.assert_close(value, main_model[name], rtol=0, atol=0)
        torch.testing.assert_close(value, pre_crash["player"]["network"][name], rtol=0, atol=0)
    assert any(not torch.equal(scratch["network"][n], v) for n, v in main_model.items())
    assert (tmp_path / "PROGRESS.md").read_text().count("exploiter |") == 2
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["update"] for row in rows] == [1, 2, 3]
    assert len(list((tmp_path / "active").glob("*.pt"))) == 3


def test_full_archive_and_role_specific_pfsp(tmp_path):
    cfg, _ = load_profile("configs/checks/lol_smoke")
    cfg = replace(cfg, run=replace(cfg.run, device="cpu"), selfplay=replace(
        cfg.selfplay, league_mode="mixed_league", active_opponents=2, strata="uniform")).validate()
    from types import SimpleNamespace
    trainer = SimpleNamespace(config=cfg, rng=np.random.default_rng(9))
    league = MixedLeague(trainer, tmp_path, 1)
    league.state = dict(archive=["main/a", "main/b", "main/c", "main-exploiter/d"],
                        rates={"main": {}, "league-exploiter": {key: {"ema": float(key in "cd"), "games": 20}
                                                               for key in "abcd"}},
                        players={"main-exploiter": "active/e", "league-exploiter": "active/f"},
                        target="main/b")
    covered, challengers = set(), set()
    for _ in range(80):
        first, second = league.opponents("league-exploiter")
        assert first.weight > second.weight
        covered.update([first.file.name, second.file.name])
        mixture = league.opponents("main")
        assert len(mixture.pfsp) + len(mixture.exploiters) == 2
        challengers.update(p.file.name for p in mixture.exploiters)
    assert covered == set("abcd") and challengers == set("def")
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
        assert config["selfplay"]["search_mode"] == "none"


def test_sync_preview_is_tracked_only_and_offline(tmp_path):
    version = tmp_path / "SPLab_V0"
    version.mkdir()
    script = version / "scripts" / "sync_5090.sh"
    script.parent.mkdir()
    script.write_bytes((ROOT / "scripts" / script.name).read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=version, check=True)
    for name in ("a b.py", "data/x", "nested/runs/x", "built.so", "gone.py"):
        path = version / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    subprocess.run(["git", "add", "."], cwd=version, check=True)
    (version / "gone.py").unlink()
    (version / "untracked.py").touch()
    for name in ("ssh", "rsync"):
        fake = tmp_path / name
        fake.write_text("#!/bin/sh\nexit 70\n")
        fake.chmod(0o755)
    proc = subprocess.run(["bash", str(script), "--dry-run", "--build"], cwd=version, check=True,
                          env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"), text=True,
                          capture_output=True)
    assert proc.stdout.splitlines()[1:-1] == ["a b.py", "scripts/sync_5090.sh"]


@pytest.mark.gpu
@pytest.mark.parametrize("game", [pytest.param("lol", marks=pytest.mark.native_lol),
                                  pytest.param("cr", marks=pytest.mark.native_cr)])
def test_private_q_cuda_mixed_rollout_and_public_deployment(tmp_path, game, monkeypatch):
    def unexpected_search(*args, **kwargs):
        pytest.fail("A pure self-play learner entered simulator search")

    monkeypatch.setattr(Trainer, "search_actions", unexpected_search)
    base, _ = load_profile(f"configs/checks/{game}_smoke")
    cfg = replace(base, environment=replace(base.environment, games=2 if game == "lol" else 1),
                  train=replace(base.train, minibatch=32, bf16=True, use_vtrace=game == "cr",
                                behavior_temperature=1.15 if game == "cr" else 1.),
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
    readout = "command_value.weight" if game == "lol" else "readout.2.weight"
    assert checkpoint["critic"][readout].abs().max() > 0
    from splab.evaluation import match
    from splab.games import get_adapter
    adapter = get_adapter(game)(cfg, "cuda")
    session = adapter.session(1, 91, training=True)
    try:
        public_obs = session.observe()
        train_obs = session.observe(training=True)
        assert not public_obs.private and train_obs.private
        assert not (public_obs.public.keys() & {"deal", "field", "resources", "privileged_feat"})
    finally:
        session.close()
    assert match(adapter, public, public, pairs=1, seed=91).games == 2
