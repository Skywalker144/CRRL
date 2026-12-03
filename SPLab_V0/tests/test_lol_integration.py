"""LoL native arena, recurrent training, Pipeline PSRO and cross-play."""

from dataclasses import replace
import sys

import numpy as np
import pytest
import torch

from splab.core.trainer import Trainer
from splab.evaluation import match, tournament
from splab.games import get_adapter
from splab.profiles import load_profile
from splab.provenance import read_json
from splab.run import run

pytestmark = pytest.mark.native_lol


def config(device):
    base, _ = load_profile("configs/checks/lol_smoke")
    return replace(base, run=replace(base.run, device=device)).validate()


def test_native_compact_observation_equals_full_prefix():
    from splab.games.lol.arena import AATROX_ENTITY_LIMIT, Batch, Cmd, load_champion, trim_entities

    arena = Batch(load_champion("aatrox"), 5, 731, 1)
    orders = np.zeros((5, 2, 3), dtype=np.int32)
    for _ in range(6):
        public = arena.observe()
        for observe in (arena.observe, arena.observe_privileged):
            expected = trim_entities(observe(), AATROX_ENTITY_LIMIT)
            compact = observe(AATROX_ENTITY_LIMIT)
            for name in expected:
                np.testing.assert_array_equal(compact[name], expected[name])
        orders[..., 0] = np.where(public["legal_cmd"][..., Cmd.W], Cmd.W, Cmd.MOVE)
        arena.advance(orders)
    with pytest.raises(ValueError, match="capacity"):
        arena.observe(0)


def test_lol_native_policy_and_paired_tournament(tmp_path):
    previously_loaded = set(sys.modules)
    cfg = config("cpu")
    adapter = get_adapter("lol")(cfg, "cpu")
    training = Trainer(cfg, tmp_path, adapter)
    checkpoint = training.policy()
    result = match(adapter, checkpoint, "bot:Random", pairs=1, seed=5)
    assert result.games == 2
    panel = tournament(adapter, {"model": checkpoint, "bot": "bot:Random"}, pairs=1, seed=5)
    assert panel["nash"]["duality_gap"] < 1e-7
    np.testing.assert_allclose(np.asarray(panel["win_rates"]) + np.asarray(panel["win_rates"]).T, 1)
    assert not any(x.startswith(("jpype", "crforge_env")) for x in set(sys.modules) - previously_loaded)


@pytest.mark.gpu
def test_lol_cuda_bptt_resume_and_p2sro(tmp_path):
    assert torch.cuda.is_available(), "CUDA integration test requires a free device"
    base = config("cuda")
    cfg = replace(base, selfplay=replace(base.selfplay, surrogate="ripo_factored", magnet_mode="mix_rev",
                                         magnet_alpha=0.01, exploration="entropy_barrier",
                                         entropy_targets=(.2, .45, .15)))
    folder = tmp_path / "trainer"
    assert run(cfg, folder, 1, None) == 0
    assert run(cfg, folder, 2, None, resume=True) == 0
    assert read_json(folder / "state.json")["update"] == 2
    assert len(list((folder / "checkpoints").glob("*.pt"))) == 3
    pipeline = replace(cfg, selfplay=replace(cfg.selfplay, league_mode="p2sro", magnet_mode="none"))
    root = tmp_path / "pipeline"
    assert run(pipeline, root, 3, None) == 0
    journal = read_json(root / "p2sro.json")
    assert journal["update"] == 3 and len(journal["population"]) >= 2
    assert journal["nash"]["duality_gap"] < 1e-7
