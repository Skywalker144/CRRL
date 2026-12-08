"""CR M1 native packing, BattleNet training, graphs and Pipeline PSRO."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch

from crrl.evaluation import match
from crrl.games.base import Observation, RolloutBatch
from crrl.games.cr.adapter import Adapter
from crrl.games.cr.catalog import CLASSIC_DECKS
from crrl.games.cr.parallel import OpeningPlan
from crrl.profiles import load_profile
from crrl.provenance import read_json, load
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
        frames.append(Observation(public | {"scalars": scalars}, {}))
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
