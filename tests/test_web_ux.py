"""CPU integration tests for the CR browser workbench."""

from importlib.util import module_from_spec, spec_from_file_location
import subprocess
import sys

import pytest

from crrl import ROOT


def _load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.native_cr
def test_cold_web_process_exits_after_closing_game_thread(tmp_path):
    script = """
from pathlib import Path
from runpy import run_path
import sys

play = run_path(sys.argv[1])
with play['GameLoop'](runs_folder=Path(sys.argv[2])) as game:
    assert game.call('state')['paused']
"""
    subprocess.run([sys.executable, "-c", script, str(ROOT / "web/cr/play_server.py"), str(tmp_path)],
                   timeout=20, capture_output=True, check=True)




@pytest.mark.native_cr
def test_cr_web_paused_boot_metadata_queue_and_2x2_coords(tmp_path):
    import torch
    from crrl.games.cr.arena import Arena
    from crrl.games.cr.catalog import CLASSIC_DECKS, Catalog

    play = _load_module("crrl_cr_web_test", ROOT / "web/cr/play_server.py")
    arena = Arena(1, threads=1, fast_headers=True, catalog=Catalog(names=CLASSIC_DECKS["xbow"]))
    try:
        match = play.Match(arena, None, torch.device("cpu"), tmp_path)
        assert match.paused is True

        state = match.state()
        meta = state["card_meta"]
        assert meta["Tesla"]["tile_size"] == 2 and meta["Tesla"]["range"] == 5.5
        assert meta["Tesla"]["deploy_ms"] == 1000 and meta["Tesla"]["lifetime_ms"] == 25000
        assert meta["Xbow"]["tile_size"] == 3 and meta["Xbow"]["range"] == 11.5
        assert meta["Xbow"]["deploy_ms"] == 3500 and meta["Xbow"]["lifetime_ms"] == 30000
        assert meta["Log"]["family"] == "spell" and meta["Log"]["spell_roll"] > 8.0
        assert meta["Log"]["spell_radius"] > 1.5 and meta["Log"]["enemy_side"] is False
        assert meta["Fireball"]["spell_radius"] == 2.5 and meta["Fireball"]["enemy_side"] is True
        assert meta["KingTower"]["tile_size"] == 4 and meta["PrincessTower"]["tile_size"] == 3

        # Verify FIFO queue allows two non-building troops on the exact same tile back-to-back.
        for seed in range(30):
            match.new_game({"opponent": "ScriptedBot", "seed": seed, "human_seat": 0})
            for _ in range(80):
                match.step()
                st = match.state()
                if st["play_open_in_ticks"] == 0 and st["human"]["elixir"] >= 9.0:
                    break
            hand = st["human"]["hand"]
            troops = [i for i, c in enumerate(hand) if c in ("IceSpirits", "Skeletons", "Knight", "Archer")]
            if len(troops) >= 2:
                s0, s1 = troops[0], troops[1]
                r0 = match.action({"slot": s0, "col": 8, "row": 10, "game_id": match.id, "card": hand[s0]})
                assert len(r0["state"]["queued_items"]) == 1
                with pytest.raises(play.RequestError):
                    match.action({"slot": s0, "col": 8, "row": 10, "game_id": match.id, "card": hand[s0]})
                r1 = match.action({"slot": s1, "col": 8, "row": 10, "game_id": match.id, "card": hand[s1]})
                assert len(r1["state"]["queued_items"]) == 2
                match.step()
                match.step()
                after = match.state()
                assert after["queued_items"] == []
                pending_cards = [p["card"] for p in after["human"]["pending"]]
                assert hand[s0] in pending_cards and hand[s1] in pending_cards
                coords = {(p["x"], p["y"]) for p in after["human"]["pending"] if p["card"] in (hand[s0], hand[s1])}
                assert coords == {(8500, 10500)}
                break
        else:
            pytest.fail("Could not find seed with two troop cards in opening hand")

        # Verify 2x2 Tesla play coordinates match spawned entity center on both seats.
        for seat in (0, 1):
            for seed in range(50):
                match.new_game({"opponent": "ScriptedBot", "seed": seed, "human_seat": seat})
                for _ in range(80):
                    match.step()
                    st = match.state()
                    if st["play_open_in_ticks"] == 0 and st["human"]["elixir"] >= 9.0:
                        break
                if "Tesla" in st["human"]["hand"]:
                    ts = st["human"]["hand"].index("Tesla")
                    match.action({"slot": ts, "col": 8, "row": 10, "game_id": match.id, "card": "Tesla"})
                    for _ in range(6):
                        match.step()
                    st = match.state()
                    tesla_plays = [p for p in st["recent_plays"] if p["seat"] == seat and p["card"] == "Tesla"]
                    tesla_ents = [e for e in st["entities"] if e["side"] == seat and e["name"] == "Tesla"]
                    assert tesla_plays and tesla_ents
                    assert (tesla_plays[-1]["x"], tesla_plays[-1]["y"]) == (tesla_ents[0]["x"], tesla_ents[0]["y"])
                    break
            else:
                pytest.fail(f"Could not find seed with Tesla in hand for seat {seat}")
    finally:
        arena.close()


@pytest.mark.native_cr
@pytest.mark.parametrize("kind", ("crrl-policy", "splab-policy"))
def test_web_loads_compatible_checkpoint(tmp_path, kind):
    from contextlib import closing
    from dataclasses import replace

    import torch

    from crrl.core.trainer import Trainer
    from crrl.games.cr.arena import Arena
    from crrl.games.cr.catalog import CLASSIC_DECKS, Catalog
    from crrl.provenance import save, write_json
    from test_cr_architectures import config

    play = _load_module("crrl_cr_web_checkpoint_test", ROOT / "web/cr/play_server.py")
    cfg = config()
    cfg = replace(cfg, environment=replace(cfg.environment, deck="classic6"))
    run = tmp_path / "run"
    checkpoint = run / "latest.pt"
    with closing(Trainer(cfg, tmp_path / "trainer")) as trainer:
        policy = trainer.policy()
        policy["kind"] = kind
        policy["identity"] = {**policy["identity"], "deal_version": 2}
        save(checkpoint, policy)
        write_json(run / "config.json", cfg.serializable())
    write_json(tmp_path / "foreign" / "config.json", [])

    arena = Arena(1, threads=1, catalog=Catalog(names=CLASSIC_DECKS["xbow"]))
    try:
        battle = play.Match(arena, None, torch.device("cpu"), tmp_path)
        assert battle.options()["run / latest.pt"] == checkpoint
        battle.new_game({"opponent": "run / latest.pt", "seed": 91})
        assert len(battle.arena.catalog.names) == 38
        state = battle.state()
        assert len(state["human"]["hand"]) == 4
        assert state["deck_title"] == "多卡组对战" and battle.replay()[1]["title"].startswith(state["deck_title"])
        battle.control({"paused": False})
        battle.step()
        before = battle.frame
        save(checkpoint, dict(policy, model={}))
        with pytest.raises(RuntimeError, match="Missing key"):
            battle.new_game({"opponent": "run / latest.pt", "seed": 92})
        assert battle.frame is before and battle.seed == 91
        battle.step()
    finally:
        if "battle" in locals() and battle.arena is not arena:
            battle.arena.close()
        else:
            arena.close()
