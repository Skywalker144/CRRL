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
@pytest.mark.parametrize("kind,deck,pool_size", (("crrl-policy", "classic6", 38), ("splab-policy", "random", 112)))
def test_web_loads_compatible_checkpoint(tmp_path, kind, deck, pool_size):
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
    fixed = tmp_path / "fixed"
    with closing(Trainer(cfg, tmp_path / "fixed-trainer")) as trainer:
        save(fixed / "latest.pt", trainer.policy())
        write_json(fixed / "config.json", cfg.serializable())
    cfg = replace(cfg, environment=replace(cfg.environment, deck=deck))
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
        battle.new_game({"opponent": "run / latest.pt", "seed": 91, "opponent_deck": "log-bait"})
        assert len(battle.arena.catalog.names) == pool_size
        state = battle.state()
        assert state["opponent_deck"] == "log-bait"
        assert len(state["human"]["hand"]) == 4
        assert state["deck_title"] == " vs ".join(play.DECK_LABELS[state[k]] for k in ("human_deck", "opponent_deck"))
        assert battle.replay()[1]["title"].startswith(state["deck_title"])
        assert {"run / latest.pt", "ScriptedBot", "HeuristicBot"} <= set(state["classic_opponents"])
        assert "fixed / latest.pt" not in state["classic_opponents"]
        with pytest.raises(play.RequestError):
            battle.new_game(dict(opponent="fixed / latest.pt", human_deck="xbow"))
        assert battle.id == state["game_id"]
        for seat in (0, 1):
            result = battle.new_game(dict(opponent=("ScriptedBot", "HeuristicBot")[seat], human_seat=seat, seed=91,
                                          human_deck="hog-cycle", opponent_deck="pekka-bridge"))
            assert result["deck_title"] == "2.6 野猪 vs 皮卡槌"
            for player, key in ((seat, "hog-cycle"), (1 - seat, "pekka-bridge")):
                dealt = {battle.card(c - 1) for c in battle.arena.dealt[0, player]}
                assert dealt == set(CLASSIC_DECKS[key])
            random = battle.new_game(dict(human_seat=seat, seed=91, opponent_deck="xbow"))
            assert random["human_deck"] == battle.new_game(dict(human_seat=seat, seed=91))["human_deck"]
            assert random["opponent_deck"] == "xbow"
        battle.new_game({"opponent": "run / latest.pt", "seed": 91})
        battle.control({"paused": False})
        battle.step()
        before = battle.frame
        save(checkpoint, dict(policy, model={}))
        with pytest.raises(RuntimeError, match="Missing key"):
            battle.new_game({"opponent": "run / latest.pt", "seed": 92})
        assert battle.frame is before and battle.seed == 91
        battle.step()
        mirror = battle.new_game(dict(opponent="fixed / latest.pt"))
        assert mirror["deck_title"] == "3.0 速弩内战" and mirror["human_deck"] == mirror["opponent_deck"] == "xbow"
        assert "ScriptedBot" not in mirror["classic_opponents"]
    finally:
        if "battle" in locals() and battle.arena is not arena:
            battle.arena.close()
        else:
            arena.close()


@pytest.mark.native_cr
def test_http11_state_wakes_on_change_and_reuses_connection(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from http.client import HTTPConnection
    import json
    from threading import Thread

    from crrl.profiles import load_profile
    from crrl.provenance import write_json

    play = _load_module("crrl_http", ROOT / "web/cr/play_server.py")
    with play.GameLoop(runs_folder=tmp_path) as game, play.PlayHTTPServer(("127.0.0.1", 0), game, tmp_path) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)

        def get(query=""):
            conn.request("GET", "/api/state" + query)
            response = conn.getresponse()
            assert response.version == 11 and response.status == 200
            body = response.read()
            assert len(body) == int(response.getheader("Content-Length"))
            return json.loads(body)

        try:
            initial = get()
            sock = conn.sock
            assert initial["card_meta"] and initial["opponents"] and not initial["classic_opponents"]
            conn.request("POST", "/api/new_game", json.dumps({"human_deck": "xbow"}),
                         {"Content-Type": "application/json"})
            error = conn.getresponse()
            assert error.status == 400 and json.loads(error.read())["error"]
            conn.request("POST", "/api/new_game", json.dumps({"opponent_deck": "unknown"}),
                         {"Content-Type": "application/json"})
            error = conn.getresponse()
            assert error.status == 400 and json.loads(error.read())["error"]
            cfg, _ = load_profile(ROOT / "configs/checks/cr_smoke")
            cfg = replace(cfg, environment=replace(cfg.environment, deck="classic6"))
            published = tmp_path / "published"
            write_json(published / "config.json", cfg.serializable())
            (published / "latest.pt").touch()
            conn.request("GET", "/api/opponents")
            options = json.loads(conn.getresponse().read())
            assert "published / latest.pt" in options["opponents"]
            assert "published / latest.pt" in options["classic_opponents"]
            assert options["game_id"] == initial["game_id"] and "card_meta" not in options
            # Reading a known game bypasses both the static metadata and disk discovery.
            monkeypatch.setattr(play, "runs_opponents", lambda *_: pytest.fail("disk scan in state poll"))
            query = "?game=" + initial["game_id"]
            lite = get(query)
            assert lite["tick"] == 0 and "card_meta" not in lite and "opponents" not in lite
            with ThreadPoolExecutor(max_workers=1) as pool:
                waiting = pool.submit(get, query + "&since=" + str(lite["revision"]))
                game.call("control", {"paused": False})
                active = waiting.result(timeout=3)
                frame = get(query + "&since=" + str(active["revision"]))
            assert frame["tick"] > 0 and frame["revision"] > active["revision"]
            assert conn.sock is sock
            server.shutdown()
            worker.join(timeout=2)
            server.server_close()
            assert not worker.is_alive()
        finally:
            conn.close()
            server.shutdown()
            worker.join(timeout=2)
