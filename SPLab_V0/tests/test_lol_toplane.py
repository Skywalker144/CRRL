"""Native mechanics, information boundaries, offline replay and SPLab policy integration."""

from collections import Counter
from dataclasses import replace
import json
from importlib.util import find_spec
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from splab.games.lol_toplane import Batch, Cmd, DT, FIELDS, Item, Kind, _toplane
from splab.games.lol_toplane.adapter import Adapter
from splab.games.lol_toplane.bots import actions
from splab.games.lol_toplane.replay_html import play_replay

G, F, U = (FIELDS[k] for k in ("global", "fighters", "entities"))
WAIT = (Cmd.WAIT, 0, 0, 0)


def order(cmd, direction=0, distance=0, item=0):
    return cmd, direction, distance, item


def game(blue=None, red=None, minions=(), towers=({}, {}), **kwargs):
    return Batch(scenario={"champions": [blue or {}, red or {}], "turrets": towers, "minions": minions}, **kwargs)


def step(batch, blue=WAIT, red=WAIT):
    return batch.batch_step(np.asarray([blue, red], dtype=np.int32))


def advance(batch, steps):
    for _ in range(steps):
        step(batch)


def champ(batch, seat=0, target=0, *, public=False):
    obs = batch.obs() if public else batch.priv_obs()
    return dict(zip(F, obs["fighters"][seat, target]))


def entities(batch, seat=0, *, public=False):
    obs = batch.obs() if public else batch.priv_obs()
    return [dict(zip(U, e)) for e in obs["entities"][seat, obs["entity_mask"][seat]]]


def minion(side, kind, x, y=0, **extras):
    return dict(side=side, kind=kind, x=x, y=y, **extras)


def inventory(c):
    return [int(c[f"slot{k}"]) for k in range(6) if c[f"slot{k}"] >= 0]


def test_build_symmetry_terrain_and_isolation():
    assert Path(_toplane.__file__).suffix == ".so"
    assert Path(_toplane.__file__).parent.name == "lol_toplane"
    # Other game tests may already have loaded their runtimes in the pytest process.
    subprocess.run([sys.executable, "-c", """
import sys
from splab.games.lol_toplane import Batch, adapter, bots, replay_html
Batch().obs()
assert not any(n.startswith(("crforge", "jpype", "splab.games.cr", "splab.games.lol.")) for n in sys.modules)
"""], check=True)
    arena = Batch()
    for obs in (arena.obs(), arena.priv_obs()):
        for array in obs.values():
            np.testing.assert_array_equal(array[0], array[1])
    native = arena.priv_obs()
    assert native["fighters"][0, 0, F["x"]] == -native["fighters"][0, 1, F["x"]]
    t0, t1, *brushes = entities(arena)
    assert t0["x"] == -t1["x"] and t0["y"] == t1["y"] and t0["radius"] == 775
    assert [b["kind"] for b in brushes] == [Kind.BUSH]*3
    assert brushes[0]["x"] == -brushes[2]["x"] and brushes[1]["x"] == 0
    for edge in ("upper", "lower"):
        pts = _toplane.MAP[edge]
        assert pts == [(-x, y) for x, y in reversed(pts)]

    arena = game(dict(x=-2570, y=-145))
    step(arena, order(Cmd.MOVE, 0, 4))
    advance(arena, 12)
    c = champ(arena)
    assert c["x"] == pytest.approx(t0["x"]-(_toplane.MAP["tower_radius"]+35))
    step(arena, order(Cmd.FLASH, 8, 4))
    step(arena, order(Cmd.MOVE, 8, 4))
    advance(arena, 15)
    c = champ(arena)
    assert c["y"] == pytest.approx(np.interp(c["x"], *np.array(_toplane.MAP["upper"]).T)-35, abs=.002)


@pytest.mark.parametrize("winner", [0, 1])
def test_first_blood_and_terminal_freeze(winner):
    pair = [dict(x=-75), dict(x=75)]
    pair[1-winner]["hp"] = 10
    arena = game(*pair)
    orders = [WAIT, WAIT]
    orders[winner] = order(Cmd.ATTACK)
    done, _ = step(arena, *orders)
    assert not done[0]
    done, score = step(arena)
    assert done[0] and score[0] == 1-winner
    assert arena.status()["result"] == "first_blood"
    assert arena.status()["time"] < .4
    frozen = arena.priv_obs()
    step(arena, order(Cmd.MOVE), order(Cmd.Q))
    for key, arr in arena.priv_obs().items():
        np.testing.assert_array_equal(frozen[key], arr)


def test_simultaneous_lethal_is_draw_and_timeout_is_exact():
    arena = game(dict(x=-100, hp=10), dict(x=100, hp=10))
    step(arena, order(Cmd.ATTACK), order(Cmd.ATTACK))
    done, score = step(arena)
    assert done[0] and score[0] == .5 and arena.status()["result"] == "first_blood"
    arena = Batch(max_time=.37)
    advance(arena, 2)
    assert arena.status() == dict(time=.37, result="timeout", score=.5, wave=0)


def test_first_tower_and_backdoor_damage():
    def strike(escorted, hp=5000):
        wave = [minion(0, Kind.CASTER, 1920, 60, ready=50)] if escorted else []
        arena = game(dict(x=2175, y=-145), minions=wave, towers=({}, dict(hp=hp, ready=50)))
        assert entities(arena)[1]["backdoor"] == (not escorted)
        step(arena, order(Cmd.SIEGE))
        step(arena)
        return arena
    protected, exposed = strike(False), strike(True)
    damage = lambda a: 5000-entities(a)[1]["hp"]
    assert damage(protected) == pytest.approx(.2*damage(exposed), abs=.001)
    assert damage(exposed) == pytest.approx(60/1.4, abs=.001)
    winner = strike(True, hp=10)
    assert winner.status()["result"] == "first_tower" and winner.status()["score"] == 1


@pytest.mark.parametrize("kind, bounty, xp", [(Kind.MELEE,21,60.45),(Kind.CASTER,14,29.76),(Kind.CANNON,60,93)])
def test_last_hit_bounties_and_hundred_cs(kind, bounty, xp):
    arena = game(dict(x=0, cs=99), minions=[minion(1,kind,110,hp=5,ready=30)])
    step(arena, order(Cmd.LAST_HIT))
    step(arena)
    verdict = arena.status()
    assert verdict["result"] == "100_cs" and verdict["score"] == 1
    c = champ(arena)
    assert c["cs"] == 100 and c["xp"] == pytest.approx(xp)
    assert c["gold"] == pytest.approx(500 + 2*verdict["time"] + bounty, abs=.0001)


@pytest.mark.parametrize("level, xp, unlock", [(1,250,Cmd.E),(2,630,Cmd.W),(5,2370,Cmd.R)])
def test_proximity_xp_level_stats_unlock_even_without_last_hit(level, xp, unlock):
    wave = [minion(0,Kind.MELEE,-40), minion(1,Kind.MELEE,40,hp=2)]
    arena = game(dict(x=-240, xp=xp), minions=wave)
    before = champ(arena)
    assert before["level"] == level and not arena.legal_mask()["legal_cmd"][0,unlock]
    advance(arena, 1)
    after = champ(arena)
    assert after["cs"] == 0 and after["gold"] == pytest.approx(500.4)
    assert after["xp"] == pytest.approx(xp+60.45) and after["level"] == level+1
    assert all(after[k] > before[k] for k in ("hp","max_hp","ad","armor","attack_speed"))
    assert arena.legal_mask()["legal_cmd"][0,unlock]
    remote = game(dict(x=-3800), minions=wave)
    step(remote)
    assert champ(remote)["xp"] == 0
    capped = game(dict(x=-240, xp=7290), minions=wave)
    step(capped)
    assert champ(capped)["level"] == 11


def test_three_wave_schedule_and_ranged_projectiles():
    arena = Batch()
    for wave in (1,2,3):
        until = 5+30*(wave-1)
        while arena.status()["time"]+DT < until-1e-6:
            step(arena)
        assert arena.status()["wave"] == wave-1
        step(arena)
        assert arena.status()["time"] == pytest.approx(until) and arena.status()["wave"] == wave
        for side in (1,-1):
            spawned = [e["kind"] for e in entities(arena) if e["side"]==side and abs(e["x"])>3300]
            assert Counter(spawned) == Counter({Kind.MELEE:3, Kind.CASTER:3, Kind.CANNON:int(wave==3)})
    wave = [minion(0,Kind.CASTER,-200), minion(0,Kind.CANNON,-200,10), minion(1,Kind.MELEE,110)]
    arena = game(minions=wave)
    step(arena)
    kinds = {e["kind"] for e in entities(arena)}
    assert {Kind.CASTER_SHOT, Kind.CANNON_SHOT} <= kinds
    advance(arena, 2)
    target = next(e for e in entities(arena) if e["side"]==-1 and e["kind"]==Kind.MELEE)
    assert target["hp"] == pytest.approx(477-24-40)


def test_turret_minion_priority_distance_and_champion_aggro():
    wave = [minion(1,kind,-2350+delta,-145,ready=40) for kind,delta in
            [(Kind.CASTER,130),(Kind.MELEE,180),(Kind.CANNON,320),(Kind.CANNON,240)]]
    for n, expected in ((4,Kind.CANNON),(2,Kind.MELEE),(1,Kind.CASTER),(0,None)):
        arena = game(dict(x=-1920,y=-145),dict(x=-1730,y=-145),minions=wave[:n])
        step(arena)
        ents = entities(arena)
        tower = ents[0]
        if expected is None:
            assert tower["target"] == 1
        else:
            chosen = next(e for e in ents if e["id"]==tower["target"] and e["kind"]==expected)
            if n==4:
                assert chosen["x"] < -2070
    # Blue minions normally attack red minions. A red hit on the blue champion draws both defenses.
    arena = game(dict(x=-1950,y=0),dict(x=-1740,y=0),
                 minions=[minion(0,Kind.MELEE,-1880,30,ready=30),*wave])
    step(arena, WAIT, order(Cmd.ATTACK))
    before = entities(arena)
    ally = next(e for e in before if e["side"]==1 and e["kind"]==Kind.MELEE)
    assert ally["target"] >= 4 and before[0]["target"]>=4
    step(arena)
    after = entities(arena)
    ally = next(e for e in after if e["side"]==1 and e["kind"]==Kind.MELEE)
    assert ally["target"] == 1 and after[0]["target"] == 1
    assert ally["aggro"] > 0 and after[0]["aggro"] > 0


def test_ramping_turret_shots_cap_at_120_percent():
    arena = game(red=dict(x=-1790, y=-145), start_level=11)
    initial = champ(arena, seat=1)
    hp = initial["hp"]
    hits = []
    for _ in range(35):
        step(arena)
        current = champ(arena, seat=1)["hp"]
        if hp-current > 5:
            hits.append(hp-current)
        hp = current
        if len(hits)==5:
            break
    base = 150*100/(100+initial["armor"])
    assert hits == pytest.approx(np.array([1,1.4,1.8,2.2,2.2])*base, abs=.5)


def test_fog_bitwise_no_leak_masks_memory_and_privileged_truth():
    def concealed(x,y,hp,cd,rich):
        return game(dict(x=-80,y=245), dict(x=x,y=y,hp=hp,q_cd=cd,gold=rich,inventory=[Item.LONG_SWORD]))
    a,b = concealed(0,410,150,0,0), concealed(100,470,600,12,1500)
    for k,arr in a.obs().items():
        assert arr[0].tobytes() == b.obs()[k][0].tobytes(), k
    assert not a.obs()["fighter_mask"][0,1] and not a.obs()["fighters"][0,1].any()
    assert not a.legal_mask()["legal_cmd"][0,Cmd.ATTACK]
    for k in ("x","y","hp","q_cd","gold"):
        assert champ(a,target=1)[k] != champ(b,target=1)[k]
    assert inventory(champ(a,target=1)) == [Item.LONG_SWORD]

    arena = game(dict(x=-160,y=185), dict(x=0,y=280))
    assert arena.obs()["fighter_mask"][0,1]
    step(arena, WAIT, order(Cmd.MOVE,8,2))
    first = arena.obs()["global"][0]
    assert not arena.obs()["fighter_mask"][0,1] and first[G["seen_before"]]
    advance(arena, 2)
    later = arena.obs()["global"][0]
    assert first[G["last_seen_y"]] == later[G["last_seen_y"]] < champ(arena,target=1)["y"]
    assert later[G["time_since_seen"]]-first[G["time_since_seen"]] == pytest.approx(.4)


def test_shared_vision_bush_facecheck_reveal_and_blind_q():
    foe = dict(x=60,y=460)
    assert game(dict(x=-100,y=455),foe).obs()["fighter_mask"][0,1]
    assert game(dict(x=0,y=335),dict(x=0,y=390)).obs()["fighter_mask"][0,1]
    hidden = game(red=foe, minions=[minion(0,Kind.CASTER,0,230)])
    assert not hidden.obs()["fighter_mask"][0,1]
    assert game(red=foe,minions=[minion(0,Kind.CASTER,-160,455)]).obs()["fighter_mask"][0,1]
    assert game(red=dict(x=350),minions=[minion(0,Kind.MELEE,-300)]).obs()["fighter_mask"][0,1]
    assert game(red=dict(x=-1560,y=-145)).obs()["fighter_mask"][0,1]
    arena = game(dict(x=0,y=180),foe)
    before = champ(arena,target=1)["hp"]
    step(arena, order(Cmd.ATTACK))
    advance(arena, 2)
    assert champ(arena,target=1)["hp"] == before
    step(arena, order(Cmd.Q,8))
    advance(arena, 2)
    assert champ(arena,target=1)["hp"] < before and not arena.obs()["fighter_mask"][0,1]
    step(arena, WAIT, order(Cmd.ATTACK))
    assert arena.obs()["fighter_mask"][0,1]
    advance(arena, 8)
    assert not arena.obs()["fighter_mask"][0,1]


def test_entering_fog_during_autoattack_windup_breaks_target_lock():
    arena = game(dict(x=-195,y=242),dict(x=0,y=325))
    assert arena.legal_mask()["legal_cmd"][0,Cmd.ATTACK]
    step(arena,order(Cmd.ATTACK),order(Cmd.MOVE,8,2))
    step(arena)
    assert not arena.obs()["fighter_mask"][0,1]
    target = champ(arena,target=1)
    assert target["hp"] == target["max_hp"] and champ(arena)["passive_cd"] == 0


def test_aatrox_q_chain_timing_sweetspots_dash_flash_and_w_escape():
    arena = game(dict(x=-280),dict(x=280),start_level=6)
    step(arena, order(Cmd.Q))
    step(arena)
    assert champ(arena,target=1)["hp"] == champ(arena,target=1)["max_hp"]
    step(arena)
    c = champ(arena,target=1)
    expected = (40+.75*79.75)*1.75/(1+c["armor"]/100)
    assert c["max_hp"]-c["hp"] == pytest.approx(expected, abs=.05)
    assert c["airborne"] == pytest.approx(.25) and not arena.legal_mask()["legal_cmd"][0,Cmd.Q]
    advance(arena, 2)
    step(arena, order(Cmd.Q))
    step(arena, order(Cmd.E,0,2))
    step(arena)
    assert champ(arena)["q_stage"]==2 and champ(arena,target=1)["airborne"] > 0
    advance(arena, 2)
    step(arena, order(Cmd.Q))
    step(arena, order(Cmd.FLASH,0,1))
    step(arena)
    assert champ(arena)["q_stage"]==0 and champ(arena)["q_cd"] == pytest.approx(10)
    assert champ(arena,target=1)["airborne"] > 0 and champ(arena)["flash_cd"]>299

    def chain(escape):
        a = game(dict(x=-300),dict(x=300),start_level=6)
        step(a,order(Cmd.W))
        advance(a,3)
        assert Kind.TETHER in {e["kind"] for e in entities(a)}
        hp = champ(a,target=1)["hp"]
        step(a, WAIT, order(Cmd.FLASH,8,4) if escape else order(Cmd.MOVE,16,1))
        advance(a,8)
        assert Kind.TETHER not in {e["kind"] for e in entities(a)}
        return hp, champ(a,target=1)
    hp, trapped = chain(False)
    assert trapped["hp"] < hp-20
    hp, escaped = chain(True)
    assert escaped["hp"] >= hp
    arena = game(dict(x=-400),dict(x=0),minions=[minion(1,Kind.MELEE,-230)],start_level=3)
    step(arena, order(Cmd.W))
    advance(arena, 4)
    assert champ(arena,target=1)["hp"] == champ(arena,target=1)["max_hp"]
    assert not any(e["kind"]==Kind.TETHER for e in entities(arena))


def test_recall_damage_movement_cancel_completion_and_fountain_heal():
    for victim, attacker, source in [(dict(x=0),dict(x=200),"champion"),(dict(x=1950),{},"tower")]:
        arena = game(victim, attacker)
        step(arena, order(Cmd.RECALL), order(Cmd.ATTACK) if source=="champion" else WAIT)
        assert champ(arena)["recall"] > 0
        advance(arena,4)
        assert champ(arena)["recall"] == 0 and champ(arena)["hp"] < champ(arena)["max_hp"]
    arena = game(dict(x=-650,hp=200))
    step(arena, order(Cmd.RECALL))
    step(arena, order(Cmd.MOVE,16))
    assert champ(arena)["recall"] == 0
    step(arena, order(Cmd.RECALL))
    advance(arena,38)
    assert champ(arena)["recall"] == pytest.approx(.2) and not arena.obs()["global"][0,G["in_fountain"]]
    step(arena)
    at_home = champ(arena)
    assert arena.obs()["global"][0,G["in_fountain"]] and at_home["x"] == _toplane.MAP["fountain_x"]
    advance(arena,5)
    assert champ(arena)["hp"] > at_home["hp"]+60


def test_dynamic_shop_components_slots_affordability_and_disabled_shop():
    def purchase(arena,item,price):
        assert arena.legal_mask()["legal_shop"][0,item]
        gold = champ(arena)["gold"]
        step(arena, order(Cmd.BUY,item=item))
        assert champ(arena)["gold"] == pytest.approx(gold-price+2*DT,abs=.002)

    arena = game(dict(gold=1550))
    start = champ(arena)
    purchase(arena,Item.DORANS_BLADE,450)
    assert champ(arena)["ad"] == start["ad"]+10 and champ(arena)["max_hp"] == start["max_hp"]+80
    purchase(arena,Item.LONG_SWORD,350)
    purchase(arena,Item.LONG_SWORD,350)
    purchase(arena,Item.CAULFIELDS_WARHAMMER,400)
    c = champ(arena)
    assert inventory(c) == [Item.DORANS_BLADE,Item.CAULFIELDS_WARHAMMER]
    assert c["ad"] == start["ad"]+35 and c["haste"] == 10
    assert not arena.legal_mask()["legal_cmd"][0,Cmd.BUY]

    cases = [(Item.PLATED_STEELCAPS,[Item.BOOTS,Item.CLOTH_ARMOR],500),
             (Item.SUNDERED_SKY,[Item.CAULFIELDS_WARHAMMER,Item.RUBY_CRYSTAL,Item.PICKAXE],425),
             (Item.SUNDERED_SKY,[Item.LONG_SWORD,Item.LONG_SWORD,Item.RUBY_CRYSTAL,Item.PICKAXE],825)]
    for target,parts,cost in cases:
        filler = [Item.HEALTH_POTION]*(6-len(parts))
        arena = game(dict(inventory=parts+filler,gold=cost))
        assert not arena.legal_mask()["legal_shop"][0,Item.DORANS_BLADE]
        purchase(arena,target,cost)
        assert sorted(inventory(champ(arena))) == sorted([target,*filler])
        short = game(dict(inventory=parts+filler,gold=cost-1))
        assert not short.legal_mask()["legal_shop"][0,target]
        step(short, order(Cmd.BUY,item=target))
        assert inventory(champ(short)) == parts+filler
    for arena in (game(dict(x=0,gold=5000)),Batch(enable_shop=False)):
        assert not arena.legal_mask()["legal_shop"][0].any() and not arena.obs()["legal_cmd"][0,Cmd.BUY]
        step(arena, order(Cmd.BUY,item=Item.DORANS_BLADE))
        assert inventory(champ(arena)) == []


def test_potion_consumption_refill_and_steelcaps_mitigation():
    for item in (Item.HEALTH_POTION,Item.REFILLABLE_POTION):
        arena = game(dict(x=-800,hp=200,inventory=[item]))
        step(arena,order(Cmd.POTION))
        c = champ(arena)
        assert c["hp"] > 201 and c["potion_left"] > 11 and not arena.legal_mask()["legal_cmd"][0,Cmd.POTION]
        if item==Item.HEALTH_POTION:
            assert inventory(c) == []
        else:
            assert c["charge0"] == 1
            step(arena,order(Cmd.RECALL))
            advance(arena,39)
            assert champ(arena)["charge0"] == 2
    arena = game(dict(x=0,inventory=[Item.PLATED_STEELCAPS]),dict(x=180))
    c = champ(arena)
    step(arena,WAIT,order(Cmd.ATTACK))
    step(arena)
    delta = c["hp"]-champ(arena)["hp"]
    assert delta == pytest.approx(.9*60/1.58+(.04*650)/1.32,abs=.1)
    assert c["armor"]==58 and c["move_speed"]==390


def test_level_six_ult_and_e_healing():
    attacker = dict(x=0,hp=400)
    defender = dict(x=210)
    def damage_heal(level,items):
        a = game(dict(**attacker,inventory=items),defender,start_level=level)
        step(a,order(Cmd.ATTACK))
        step(a)
        return champ(a)["hp"]-400,champ(a,target=1)["max_hp"]-champ(a,target=1)["hp"]
    plain,_ = damage_heal(1,[])
    blade,_ = damage_heal(1,[Item.DORANS_BLADE])
    with_e,hurt = damage_heal(2,[])
    assert blade > plain+2 and with_e > plain+.15*hurt
    a = game(attacker,defender,start_level=6)
    base = champ(a)["ad"]
    step(a,order(Cmd.R))
    assert champ(a)["ult"] == 0
    step(a)
    assert champ(a)["ad"] == pytest.approx(base*1.2) and champ(a)["ult"] > 9.8
    advance(a,51)
    assert champ(a)["ult"] == 0 and champ(a)["ad"] == base


def test_actor_only_lane_bot_shops_retreats_recalls_and_last_hits():
    a = Batch()
    act = actions(a.obs())
    assert np.all(act[:,0] == Cmd.BUY) and np.all(act[:,3]==Item.DORANS_BLADE)
    a.batch_step(act)
    a.batch_step(actions(a.obs()))
    assert actions(a.obs())[0,0] == Cmd.MOVE
    for a,expected in (
        (game(dict(x=-800,hp=120)),Cmd.RECALL),
        (game(dict(x=-80,hp=120),dict(x=180)),Cmd.MOVE),
        (game(dict(x=1660),dict(x=1790)),Cmd.MOVE),
        (game(dict(x=0),minions=[minion(1,Kind.MELEE,120,hp=18)]),Cmd.LAST_HIT),
    ):
        assert actions(a.obs())[0,0] == expected


def test_complete_bot_match_and_offline_replay(tmp_path):
    path = tmp_path/"match.html"
    status = play_replay(path, seed=19)
    assert status["result"] in {"first_blood","100_cs","first_tower"}
    html = path.read_text()
    match = json.loads(re.search(r'<script id="match" type="application/json">(.*?)</script>',html,re.S)[1])
    frames = match["frames"]
    assert len(frames)>26 and frames[0]["time"] == 0 and frames[-1]["time"] == status["time"]
    assert len(match["items"]) == 12 and len(match["map"]["q_shapes"]) == 3
    assert {Kind.BUSH,Kind.MELEE,Kind.CASTER,Kind.TURRET} <= {
        e[0] for f in frames for e in f["entities"]}
    assert any(c["cast"]==Cmd.Q for f in frames for c in f["champions"])
    assert any(c["cs"]>0 for f in frames for c in f["champions"])
    assert "http://" not in html and "https://" not in html
    print(f"Bot mirror: {status['result']} at {status['time']:.2f}s, score {status['score']}, "
          f"CS {[c['cs'] for c in frames[-1]['champions']]}, {len(frames)} frames")
    # Exercise the actual JS renderer on machines with a local headless browser.
    installed = sorted((Path.home()/".cache/ms-playwright").glob("chromium_headless_shell-*/**/chrome-headless-shell"))
    browser = os.getenv("CHROME_BIN") or shutil.which("chromium") or (str(installed[-1]) if installed else None)
    if browser and find_spec("playwright"):
        from playwright.sync_api import sync_playwright
        with sync_playwright() as playwright:
            with playwright.chromium.launch(executable_path=browser, args=["--no-sandbox"]) as chrome:
                page = chrome.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(path.as_uri())
                assert "650 / 650 HP" in page.locator("#blue").inner_text()
                page.locator("#play").click()
                page.wait_for_function("Number(document.querySelector('#scrub').value) > 0")
                page.locator("#play").click()
                page.locator("#follow").check()
                page.locator("#scrub").evaluate("(s) => { s.value = s.max; s.dispatchEvent(new Event('input')) }")
                assert status["result"].replace("_"," ") in page.locator("#result").inner_text()
                assert page.locator("canvas").screenshot().startswith(b"\x89PNG")
                assert not errors
    elif browser:
        rendered = subprocess.run([browser,"--headless","--no-sandbox","--disable-gpu","--disable-dev-shm-usage",
                                   "--user-data-dir="+str(tmp_path/"browser"),"--dump-dom",path.as_uri()],
                                  capture_output=True,text=True,check=True,timeout=25)
        assert "Blue · Aatrox · Lv 1" in rendered.stdout and "650 / 650 HP" in rendered.stdout


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.gpu)])
def test_real_policy_critic_optimizer_and_native_rollout(device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    torch.manual_seed(413)
    adapter = Adapter(device=device,threads=2,start_level=3)
    actor, critic = adapter.model().to(device),adapter.critic().to(device)
    optimizer = torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=.001)
    session = adapter.session(3,932,training=True)
    assert not session.observe().private
    frames = [session.observe(training=True)]
    # Explicitly train the shop factor on an actual purchase, and disable all inactive heads.
    initial_orders = torch.zeros((6,4),dtype=torch.long,device=device)
    initial_orders[:,0],initial_orders[:,3] = Cmd.BUY,Item.DORANS_BLADE
    session.step(initial_orders.cpu().numpy())
    waiting = np.zeros((6,4),dtype=np.int32)
    for _ in range(25):
        session.step(waiting)
    frames.append(session.observe(training=True))
    public,private = adapter.rows(frames,np.array([0,0,0,1,1,1]),np.arange(6),device)
    prediction = adapter.forward(actor,public,None)
    value,q = adapter.training_critic(critic,private,None,prediction)
    assert value.shape==(6,) and q.shape==(6,len(Cmd))
    assert prediction.policy.heads[1].parent == 0
    for head in prediction.policy.heads:
        assert torch.equal(head.logits.exp().sum(-1).round(),torch.ones_like(head.logits[...,0]))
    assert prediction.policy.heads[2].logits[0,Cmd.BUY,Item.SUNDERED_SKY].isneginf()
    targets = initial_orders.clone()
    targets[3:] = torch.tensor([Cmd.MOVE,2,3,0],device=device)
    terms,active = prediction.policy.selected(targets)
    assert active[0].tolist() == [True,False,False,True] and active[-1].tolist() == [True,True,True,False]
    loss = -terms.sum(-1).mean() + value.square().mean() + q.square().mean() + prediction.value.square().mean()
    optimizer.zero_grad()
    loss.backward()
    for net in (actor,critic):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    for head in (actor.shop,actor.distance,actor.direction,critic.q):
        assert head.weight.grad.abs().sum()>0
    optimizer.step()
    # Short real actor/simulator loop, including behavior log-probs on the training generator's CPU.
    generator = torch.Generator().manual_seed(12)
    with torch.no_grad():
        for temp in (1.,.7,0.):
            obs = session.observe().public
            out = adapter.act(actor,obs,None,generator,temp)
            choices = out.actions.cpu().numpy()
            assert obs["legal_cmd"][np.arange(6),choices[:,0]].all()
            assert (choices[choices[:,0]!=Cmd.BUY,3]==0).all()
            assert torch.isfinite(out.logp).all()
            if temp!=1:
                assert torch.isfinite(out.behavior_logp).all()
            session.step(choices)
    session.close()


def test_worker_count_determinism_input_validation_and_session_reset():
    with pytest.raises(ValueError):
        Batch(start_level=12)
    with pytest.raises(ValueError):
        Batch(scenario={"typo":True})
    a,b = Batch(5,77,1),Batch(5,77,3)
    # Crossing a spawn and observing both seats exercises independent OpenMP worlds.
    for _ in range(75):
        obs = a.obs()
        orders = actions(obs)
        a.batch_step(orders); b.batch_step(orders.reshape(5,2,4))
    for name,arr in a.priv_obs().items():
        np.testing.assert_array_equal(arr,b.priv_obs()[name])
    for bad in (np.zeros((5,2,3),dtype=int),np.full((10,4),-1),np.zeros((10,4))):
        with pytest.raises(ValueError):
            a.batch_step(bad)
    adapter = Adapter(max_time=.37)
    training = adapter.session(1,0,training=True)
    evaluation = adapter.session(1,0)
    for session in (training,evaluation):
        session.step(np.asarray([WAIT,WAIT]))
        assert session.step(np.asarray([WAIT,WAIT])).done[0]
    assert training.native.status()["time"] == 0 and evaluation.native.status()["time"] == .37


def test_mirror_state_through_wave_contact():
    arena = Batch(seed=948)
    for k in range(130):
        if k % 5 == 0:
            for fields in (arena.obs(), arena.priv_obs()):
                for data in fields.values():
                    np.testing.assert_allclose(data[0],data[1],rtol=1e-6,atol=1e-5)
        arena.batch_step(actions(arena.obs()))


def test_actual_hidden_movement_and_potion_do_not_change_actor_bytes():
    blue = dict(x=-250,y=210)
    red = dict(x=30,y=455,hp=350,inventory=[Item.HEALTH_POTION])
    a,b = game(blue,red),game(blue,red)
    for choice in (order(Cmd.POTION),order(Cmd.MOVE,0,0),WAIT):
        step(a,WAIT,choice)
        step(b)
        for key, left in a.obs().items():
            assert left[0].tobytes() == b.obs()[key][0].tobytes(), key
    assert champ(a,target=1)["hp"] > champ(b,target=1)["hp"]
    assert champ(a,target=1)["x"] < champ(b,target=1)["x"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_shared_trainer_with_explicit_adapter(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    from splab.config import Config, Environment, Network, Run, SelfPlay, Train
    from splab.core.trainer import Trainer
    cfg = Config(Environment(game="lol_toplane", games=2, threads=2, limit=.8),
                 Network(width=32,layers=1,heads=4), SelfPlay(cf_regret_weight=.03),
                 Train(rollout_steps=8,minibatch=16,bf16=True), Run(device=device))
    trainer = Trainer(cfg,tmp_path,adapter=Adapter(cfg,device))
    metrics = trainer.train()
    assert metrics["episodes"] == 4 and metrics["decisions"] == 32
    assert metrics["grad_norm"] > 0 and np.isfinite(metrics["loss"])
    assert "command_value_loss" in metrics and "entropy_shop" in metrics


def test_toplane_profile_rules_and_action_heads():
    from splab.config import Config
    from splab.profiles import load_profile

    cfg, _ = load_profile("configs/lol_toplane_1v1")
    assert cfg == Config.from_dict(cfg.serializable())
    assert len(cfg.entropy_minima()) == len(Adapter.head_names)
    for changes in (dict(limit=10.), dict(start_level=6), dict(enable_shop=False)):
        variant = replace(cfg, environment=replace(cfg.environment, **changes)).validate()
        assert variant.signature() != cfg.signature()
        assert Adapter(variant).identity() != Adapter(cfg).identity()
    for changes in (dict(start_level=12), dict(champions=("zed",)), dict(limit=0)):
        with pytest.raises(ValueError):
            replace(cfg, environment=replace(cfg.environment, **changes)).validate()
    with pytest.raises(ValueError, match="divisible"):
        replace(cfg, network=replace(cfg.network, heads=5)).validate()
    for key in ("entropy_targets", "magnet_head_scales"):
        with pytest.raises(ValueError, match="action head"):
            replace(cfg, selfplay=replace(cfg.selfplay, **{key: (1.,) * 5})).validate()


def test_registered_league_retention_and_morning_report(tmp_path):
    from splab.profiles import load_profile
    from splab.provenance import digest, read_json
    from splab.run import run

    base, _ = load_profile("configs/checks/lol_toplane_smoke")
    cfg = replace(base, run=replace(base.run, device="cpu", max_snapshots=2, eval_every=2),
                  selfplay=replace(base.selfplay, generation_updates=1, admission_threshold=.5)).validate()
    assert run(cfg, tmp_path, 2, None) == 0
    initial = tmp_path / "checkpoints/update-00000000.pt"
    checksum = digest(initial)
    report = tmp_path / "evaluation/update-00000002.json"
    # Resume after a committed update whose observational report was interrupted.
    report.unlink()
    assert run(cfg, tmp_path, 4, None, resume=True) == 0
    assert digest(initial) == checksum
    assert sorted(p.stem for p in initial.parent.glob("*.pt")) == ["update-00000000", "update-00000004"]
    assert read_json(report)["LaneBot"]["draws"] == 2
    evaluation = read_json(tmp_path / "evaluation/update-00000004.json")
    s = read_json(tmp_path / "state.json")
    assert evaluation["Initial Main"]["checkpoint"] == s["archive"][0]
    assert len(s["archive"]) == 2 and len(s["admissions"]) == 2
    owned = set(s["archive"]) | {s["target"]} | set(s["active"].values()) | set(s["players"].values())
    files = {str(p.relative_to(tmp_path)) for role in (*s["active"], "active") for p in (tmp_path/role).glob("*.pt")}
    assert files == owned
    assert all(key in {Path(p).name for p in s["archive"]} for rates in s["rates"].values() for key in rates)
    main = s["last_metric"]
    assert main["policy_entropy"] == pytest.approx(sum(main[f"entropy_{h}"] for h in Adapter.head_names))
    assert np.isfinite(main["emagnet_kl"]) and main["pfsp_score"] == .5
    initial_stats = s["rates"]["main"][Path(s["archive"][0]).name]
    assert initial_stats["ema"] == .5 and initial_stats["games"] >= main["pfsp_completed"] > 0
    progress = (tmp_path / "PROGRESS.md").read_text()
    assert "LaneBot 50.0%" in progress and "Initial Main 50.0%" in progress
    assert "pending" not in progress and "PFSP Main checkpoint" in progress


def test_throughput_64_games():
    games,threads,warmup,steps,repeats = 64,4,65,320,5
    def batch():
        return Batch(games=games,seed=293,threads=threads)
    # Record legal bot decisions once, then time identical live trajectories.
    source = batch()
    trace = []
    for _ in range(warmup+steps):
        orders = actions(source.obs())
        done,_ = source.batch_step(orders)
        assert not done.any()
        trace.append(orders)
    end_state = source.priv_obs()["fighters"]
    assert source.status()["wave"]==3 and end_state[:,0,F["cs"]].min()>0
    for observe in (False,True):
        samples = []
        for _ in range(repeats):
            arena = batch()
            for orders in trace[:warmup]:
                arena.batch_step(orders)
            started = time.perf_counter()
            for orders in trace[warmup:]:
                if observe:
                    arena.obs()
                arena.batch_step(orders)
            samples.append(time.perf_counter()-started)
            np.testing.assert_array_equal(arena.priv_obs()["fighters"],end_state)
        median = float(np.median(samples))
        print(f"64 games / {threads} workers / 6 physics ticks: "
              f"{'obs + step' if observe else 'step only'} {games*steps/median:,.0f} game-steps/s "
              f"({games*steps} game-steps, median {median:.4f}s over {repeats} repetitions)")
        assert median>0
