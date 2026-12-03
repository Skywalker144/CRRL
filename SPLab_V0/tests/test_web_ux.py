"""Lightweight CPU tests for LoL and CR browser play servers."""

import asyncio
from importlib.util import module_from_spec, spec_from_file_location
import sys

import pytest

from splab import ROOT


def _load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.native_lol
def test_lol_web_two_phase_start_and_begin(tmp_path):
    from aiohttp.test_utils import TestClient, TestServer

    before = set(sys.modules)
    server = _load_module("splab_lol_web_test", ROOT / "web/lol/server.py")

    async def exercise():
        app = server.create_app(tmp_path, "cpu")
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.send_json({
                    "type": "start",
                    "opponent": "bot/AggressiveQE",
                    "hold": True,
                    "seed": 7,
                })
                started = await ws.receive_json(timeout=5)
                assert started["type"] == "start"
                assert started["waiting"] is True
                assert started["frame"]["tick"] == 0

                # While holding, server must not tick or error on premature inputs.
                await ws.send_json({"type": "input", "cmd": "move", "x": 100, "y": 0})
                with pytest.raises(asyncio.TimeoutError):
                    await ws.receive_json(timeout=0.15)

                await ws.send_json({"type": "begin"})
                began = await ws.receive_json(timeout=2)
                assert began == {"type": "began"}
                frame = await ws.receive_json(timeout=2)
                assert frame["type"] == "frame" and frame["frame"]["tick"] >= 1

                # Backward-compatible immediate start (hold omitted).
                await ws.send_json({
                    "type": "start",
                    "opponent": "bot/AggressiveQE",
                    "seed": 8,
                })
                immediate = await ws.receive_json(timeout=5)
                while immediate["type"] == "frame":
                    immediate = await ws.receive_json(timeout=5)
                assert immediate["type"] == "start" and immediate["waiting"] is False
                next_frame = await ws.receive_json(timeout=2)
                assert next_frame["type"] == "frame" and next_frame["frame"]["tick"] >= 1

    asyncio.run(exercise())
    assert "crforge_env" not in (set(sys.modules) - before)


@pytest.mark.native_cr
def test_cr_web_paused_boot_metadata_queue_and_2x2_coords(tmp_path):
    import torch
    from splab.games.cr.arena import Arena
    from splab.games.cr.catalog import CLASSIC_DECKS, Catalog

    before = set(sys.modules)
    play = _load_module("splab_cr_web_test", ROOT / "web/cr/play_server.py")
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
    assert "splab.games.lol._arena" not in (set(sys.modules) - before)
