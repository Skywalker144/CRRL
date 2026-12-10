"""CR M1 native packing, BattleNet training, graphs and Pipeline PSRO."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrl.config import LEGACY_PFSP_FIELDS
from crrl.core.league import Opponent, OpponentPool
from crrl.core.trainer import Trainer
from crrl.evaluation import match
from crrl.games.base import Observation, RolloutBatch
from crrl.games.cr.adapter import Adapter
from crrl.games.cr.catalog import CLASSIC_DECKS
from crrl.games.cr.parallel import OpeningPlan
from crrl.profiles import load_profile
from crrl.provenance import read_json, load, save
from crrl.run import run

pytestmark = pytest.mark.native_cr


def config(device):
    base, _ = load_profile("configs/checks/cr_smoke")
    return replace(base, run=replace(base.run, device=device),
                   train=replace(base.train, epochs=2, minibatch=64, cuda_graph=device == "cuda")).validate()


def test_cr_engine_packing_and_builtin_bot(tmp_path, monkeypatch):
    monkeypatch.setenv("CRRL_CR_PACKER", "native")
    cfg = config("cpu")
    adapter = Adapter(cfg, "cpu")
    # This native-only test exercises a full side-balanced game without a neural rollout.
    result = match(adapter, "bot:ScriptedBot", "bot:ScriptedBot", pairs=1, seed=5)
    assert result.games == 2


def test_classic6_rollout_metrics_use_learning_seats_and_raw_scores():
    base = config("cpu")
    cfg = replace(base, environment=replace(base.environment, deck="classic6"))
    adapter = Adapter(cfg, "cpu")
    adapter.blueprint()
    names = (("hog-cycle", "hog-cycle"), ("log-bait", "log-bait"), ("xbow", "lava-balloon"))
    opening = OpeningPlan((101, 102, 103), tuple((CLASSIC_DECKS[a], CLASSIC_DECKS[b]) for a, b in names))
    with closing(adapter.session(3, 101, opening=opening)) as session:
        public = session.observe().public
    active = np.array([[1, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0], [0, 0, 0, 0, 1, 0]], dtype=bool)
    done = np.array([[0, 0, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=bool)
    frames = []
    for at_cap in ([1, 0, 1, 1, 1, 1], [1, 0, 0, 1, 0, 1], [1, 1, 1, 1, 1, 1]):
        scalars = public["scalars"].copy()
        scalars[:, 1] = 1
        scalars[:, 2] = np.where(at_cap, 0, 0.25)
        frames.append(Observation(public | {"scalars": scalars}, {}, at_cap=np.array(at_cap, dtype=bool)))
    rollout = RolloutBatch(frames, np.zeros((3, 6, 2), dtype=int), np.zeros((3, 6, 2)), np.zeros((4, 6)),
                           np.zeros((3, 6)), np.full((3, 6), 0.1), done, active, {},
                           scores=np.array([1, 0, 0.5, 0.5, 0, 0]))
    metrics = adapter.rollout_metrics(rollout)
    assert metrics["deck_score"] == {"hog-cycle": 0.5, "log-bait": 0.5}
    assert metrics["deck_at_cap"] == {"hog-cycle": 0.5, "log-bait": 1, "xbow": 2 / 3}


@pytest.mark.gpu
def test_cr_cuda_graph_training_and_p2sro(tmp_path, monkeypatch):
    assert torch.cuda.is_available(), "CUDA integration test requires a free device"
    monkeypatch.setenv("CRRL_CR_PACKER", "native")
    base = config("cuda")
    folder = tmp_path / "trainer"
    classic = replace(base, environment=replace(base.environment, deck="classic6", games=1))
    assert run(classic, folder, 1, None) == 0
    metrics = read_json(folder / "state.json")["last_metric"]
    assert metrics["deck_score"] and metrics["deck_at_cap"]
    assert sum(metrics["deck_score"].values()) == pytest.approx(0.5 * len(metrics["deck_score"]))
    trained = load(folder / "latest.pt")
    for key in LEGACY_PFSP_FIELDS:
        del trained["config"]["selfplay"][key]
    adapter = Adapter(base, "cuda")
    result = match(adapter, trained, "bot:ScriptedBot", pairs=1, seed=6)
    assert result.games == 2

    settings = replace(base.selfplay, league_mode="p2sro", oracle_win_threshold=1.0)
    pipeline = replace(base, selfplay=settings)
    root = tmp_path / "pipeline"
    assert run(pipeline, root, 1, None, weights=folder / "latest.pt") == 0
    moved = replace(pipeline, environment=replace(pipeline.environment, threads=2))
    assert run(moved, root, 3, None, resume=True) == 0
    assert read_json(root / "config.json")["environment"]["threads"] == 2
    journal = read_json(root / "p2sro.json")
    assert journal["update"] == 3 and len(journal["population"]) >= 2
    assert journal["nash"]["duality_gap"] < 1e-7


@pytest.mark.gpu
def test_pfsp_grouped_packets_keep_seeded_actions_and_learner_targets(tmp_path, monkeypatch):
    base = config("cuda")
    cfg = replace(base, environment=replace(base.environment, games=4), train=replace(base.train, bf16=True),
                  selfplay=replace(base.selfplay, league_mode="pfsp"))
    # Use the same roster and random draws with the previous full-stat transfer path.
    legacy = replace(cfg, selfplay=replace(cfg.selfplay, league_mode="uniform_fsp"))
    with closing(Trainer(cfg, tmp_path / "grouped")) as grouped, closing(Trainer(legacy, tmp_path / "legacy")) as old:
        monkeypatch.setattr(old.adapter, "act_group", None)
        paths = (tmp_path / "a.pt", tmp_path / "b.pt")
        for path in paths:
            save(path, grouped.policy())
        opponents = tuple(Opponent(path, 0.5) for path in paths)
        expected, _ = old.collect(opponents, historical_ratio=1)
        actual, _ = grouped.collect(opponents, historical_ratio=1)
        np.testing.assert_array_equal(actual.actions, expected.actions)
        np.testing.assert_array_equal(actual.active, expected.active)
        active = expected.active
        for field in ("logp", "advantage", "targets"):
            np.testing.assert_array_equal(getattr(actual, field)[active], getattr(expected, field)[active])
        assert torch.equal(grouped.generator.get_state(), old.generator.get_state())


@pytest.mark.gpu
def test_adaptive_pfsp_resumes_from_committed_pool(tmp_path):
    base = config("cuda")
    cfg = replace(base, run=replace(base.run, seed=2), environment=replace(base.environment, games=2),
                  selfplay=replace(base.selfplay, league_mode="pfsp", pfsp_adaptive=True, pfsp_forget_rate=0.0015,
                                   historical_ratio=0.8, historical_ratio_max=1.0, snapshot_every=1))
    assert run(cfg, tmp_path, 1, None) == 0
    journal = read_json(tmp_path / "state.json")
    assert journal["last_metric"]["pfsp_completed"] == 2
    assert journal["last_metric"]["historical_ratio_eff"] == 0.8
    assert journal["last_metric"]["pfsp_weighted_score"] == 0.5
    pool = OpponentPool(cfg.selfplay, tmp_path / "opponents")
    pool.restore(journal["pool"])
    expected = pool.weighted_score(pool.distribution())
    assert run(cfg, tmp_path, 2, None, resume=True) == 0
    resumed = read_json(tmp_path / "state.json")
    assert resumed["last_metric"]["historical_ratio_eff"] == pool.historical_ratio(expected)
    assert resumed["last_metric"]["historical_ratio_eff"] > cfg.selfplay.historical_ratio
    assert resumed["last_metric"]["pfsp_weighted_score"] == expected
    assert set(resumed["pool"]) == {"history", "rates"}
