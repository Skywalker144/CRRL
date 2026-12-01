"""CR M1 native packing, BattleNet training, graphs and Pipeline PSRO."""

from dataclasses import replace
import sys

import pytest
import torch

from splab.evaluation import match
from splab.games import get_adapter
from splab.profiles import load_profile
from splab.provenance import read_json, load
from splab.run import run

pytestmark = pytest.mark.native_cr


def config(device):
    base, _ = load_profile("configs/checks/cr_smoke")
    return replace(base, run=replace(base.run, device=device),
                   train=replace(base.train, epochs=2, minibatch=64, cuda_graph=device == "cuda")).validate()


def test_cr_engine_packing_and_builtin_bot(tmp_path, monkeypatch):
    previously_loaded = set(sys.modules)
    monkeypatch.setenv("SPLAB_CR_PACKER", "native")
    cfg = config("cpu")
    adapter = get_adapter("cr")(cfg, "cpu")
    # This native-only test exercises a full side-balanced game without a neural rollout.
    result = match(adapter, "bot:ScriptedBot", "bot:ScriptedBot", pairs=1, seed=5)
    assert result.games == 2
    assert "splab.games.lol._arena" not in (set(sys.modules) - previously_loaded)


@pytest.mark.gpu
def test_cr_cuda_graph_training_and_p2sro(tmp_path, monkeypatch):
    previously_loaded = set(sys.modules)
    assert torch.cuda.is_available(), "CUDA integration test requires a free device"
    monkeypatch.setenv("SPLAB_CR_PACKER", "native")
    base = config("cuda")
    folder = tmp_path / "trainer"
    assert run(base, folder, 1, None) == 0
    trained = load(folder / "latest.pt")
    adapter = get_adapter("cr")(base, "cuda")
    result = match(adapter, trained, "bot:ScriptedBot", pairs=1, seed=6)
    assert result.games == 2

    settings = replace(base.selfplay, league_mode="p2sro", oracle_win_threshold=1.0)
    pipeline = replace(base, selfplay=settings)
    root = tmp_path / "pipeline"
    assert run(pipeline, root, 1, None, weights=folder / "latest.pt") == 0
    assert run(pipeline, root, 3, None, resume=True) == 0
    journal = read_json(root / "p2sro.json")
    assert journal["update"] == 3 and len(journal["population"]) >= 2
    assert journal["nash"]["duality_gap"] < 1e-7
    assert "splab.games.lol._arena" not in (set(sys.modules) - previously_loaded)
