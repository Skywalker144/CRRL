"""Information sets, targeting and deployment in the native Aatrox bush arena."""

from contextlib import closing
from dataclasses import replace
import os
import subprocess

import numpy as np
import pytest
import torch

from splab import ROOT
from splab.profiles import load_profile

pytestmark = pytest.mark.native_lol
SMOKE = "configs/checks/lol_bushes_smoke"
NOOP = (0, 0, 0)


def duel(positions, hp=(1000, 1000), **options):
    from splab.games.lol.arena import Duel, load_champion
    game = Duel(load_champion("aatrox", enable_bushes=True, **options), 19)
    game.scenario(positions, hp)
    return game


def order(game, seat, cmd, target=(0, 0), ticks=1):
    actions = [NOOP, NOOP]
    actions[seat] = (int(cmd), *target)
    game.advance(actions, points=(True, True), ticks=ticks)


def vision(obs):
    from splab.games.lol.arena import global_fields
    return dict(zip(global_fields(True), obs["global_feat"], strict=True))


def assert_bits(left, right):
    assert left.keys() == right.keys()
    for field, a in left.items():
        b = right[field]
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), field


@pytest.mark.parametrize("positions", [((230, 210), (0, 500)), ((-115, 560), (145, 525)),
                                       ((0, -525), (0, 525))])
def test_seat_rotation_and_mirror(positions):
    game = duel(positions)
    bushes = game.snapshot()["bushes"]
    assert len(bushes) == 2 and bushes[0]["radius"] == bushes[1]["radius"]
    np.testing.assert_equal(bushes[0]["center"], -np.array(bushes[1]["center"]))
    rotated = duel(-np.array(positions)[::-1])
    reflected = duel(np.array(positions) * [1, -1])
    for seat in (0, 1):
        original = game.observe(seat)
        assert_bits(original, rotated.observe(1-seat))
        assert_bits(original, reflected.observe(seat, mirror=True))
        own = game.snapshot()["players"][seat]
        assert vision(original)["self_in_bush"] == own["in_bush"]
        assert vision(original)["enemy_visible"] == game.snapshot()["players"][1-seat]["visible"]


@pytest.mark.parametrize("delay", [0, 6])
@torch.inference_mode()
def test_hidden_state_changes_are_bit_invisible_to_recurrent_actor(delay):
    from splab.games.lol.adapter import Adapter
    from splab.games.lol.arena import Cmd, FIELDS, select_obs
    from splab.games.lol.policy import tensor_obs

    # Different HP, positions, velocity, aim, Flash/E cooldowns and R cast state.
    # Every decision below leaves both opponents in the same unobserved bush.
    a = duel(((200, 0), (-30, 495)), hp=(940, 780), delay_ticks=delay)
    b = duel(((200, 0), (35, 550)), hp=(940, 432), delay_ticks=delay)
    cfg, _ = load_profile(SMOKE)
    model = Adapter(cfg, "cpu").model().eval()
    memories = [model.initial(1, "cpu") for _ in (a, b)]
    for cmd, target in [(Cmd.R, (0, 0)), (Cmd.FLASH, (72, 515)), (Cmd.E, (125, 520)),
                        (Cmd.NOOP, (0, 0)), (Cmd.NOOP, (0, 0))]:
        order(a, 1, Cmd.NOOP, ticks=2)
        order(b, 1, cmd, target, ticks=2)
        observations = [g.observe(0) for g in (a, b)]
        assert_bits(*observations)
        assert not observations[0]["fighter_feat"][1].any()
        v = vision(observations[0])
        assert (v["enemy_visible"], v["last_seen_x"], v["last_seen_y"], v["time_since_last_seen"]) == (0, 0, 0, 1)
        outputs = []
        for i, obs in enumerate(observations):
            inputs = select_obs(tensor_obs(obs, "cpu"), (None, None))
            trunk, _, _, memories[i] = model(inputs, memories[i], auxiliary=False)
            cmd_logits, direction_logits, base = model.actor.first_two(trunk)
            commands = torch.arange(cmd_logits.shape[-1])[:, None]
            directions = torch.arange(direction_logits.shape[-1])
            dist_logits = model.actor.distance(base[..., None, None, :], commands, directions)
            outputs.append(dict(cmd=cmd_logits.numpy(), direction=direction_logits.numpy(), dist=dist_logits.numpy(),
                                state=memories[i].numpy()))
        assert_bits(*outputs)
        for g in (a, b):
            full = g.observe_privileged(0)
            own, enemy = g.snapshot()["players"]
            assert full["fighter_feat"][1, FIELDS["fighter_feat"]["hp"]] == pytest.approx(enemy["hp"]/enemy["hp_max"])
            assert full["global_feat"][FIELDS["global_feat"]["distance"]] == pytest.approx(
                np.linalg.norm(np.subtract(own["pos"], enemy["pos"])) / g.snapshot()["radius"])
            assert full["fighter_cats"][1, FIELDS["fighter_cats"]["cast_cmd"]] == enemy["cast"]
        assert a.observe_privileged(0)["fighter_feat"][1].tobytes() != b.observe_privileged(0)["fighter_feat"][1].tobytes()
    assert b.observe_privileged(0)["fighter_feat"][1, FIELDS["fighter_feat"]["r_cd"]] > 0
    assert b.observe_privileged(0)["fighter_feat"][1, FIELDS["fighter_feat"]["e_cd"]] > 0
    assert b.observe_privileged(0)["fighter_feat"][1, FIELDS["fighter_feat"]["flash_cd"]] > .99
    assert a.observe_privileged(0)["fighter_feat"][1, FIELDS["fighter_feat"]["flash_cd"]] == 0


@pytest.mark.parametrize("delay", [0, 6])
def test_snapshot_freezes_at_last_observed_location(delay):
    from splab.games.lol.arena import Cmd
    start = ((0, 0), (0, 270))
    a, b = (duel(start, delay_ticks=delay) for _ in range(2))
    initial = vision(a.observe(0))
    assert initial["enemy_visible"] == 1
    for g, target in ((a, (-60, 480)), (b, (80, 590))):
        order(g, 1, Cmd.FLASH, target, ticks=12)
    assert_bits(a.observe(0), b.observe(0))
    v = vision(a.observe(0))
    assert v["enemy_visible"] == 0
    assert (v["last_seen_x"], v["last_seen_y"]) == (initial["last_seen_x"], initial["last_seen_y"])
    assert v["time_since_last_seen"] == pytest.approx(a.snapshot()["t"] / a.snapshot()["limit"])
    # A fresh sighting signals line of sight immediately, but cannot publish a
    # measurement that originated inside an unobserved bush.
    order(b, 1, Cmd.Q, (600, 600))
    assert vision(b.observe(0))["enemy_visible"]
    if delay:
        assert not b.observe(0)["fighter_feat"][1].any()
        b.advance((NOOP, NOOP), ticks=delay)
    assert b.observe(0)["fighter_feat"][1, 0] > 0


def test_shared_bush_contact_and_departure():
    from splab.games.lol.arena import Cmd
    g = duel(((-230, 520), (135, 520)), delay_ticks=0)
    assert vision(g.observe(0))["enemy_visible"] == 0
    order(g, 0, Cmd.MOVE, (-150, 520), ticks=10)
    assert vision(g.observe(0))["enemy_visible"] == 1
    order(g, 0, Cmd.MOVE, (-270, 520), ticks=12)
    assert vision(g.observe(0))["enemy_visible"] == 0
    # Opposite sides of the boundary in contact, then outside facecheck range.
    close = duel(((-210, 520), (-130, 520)), delay_ticks=0)
    assert vision(close.observe(0))["self_in_bush"] == 0
    assert vision(close.observe(0))["enemy_visible"] == 1
    order(close, 0, Cmd.MOVE, (-380, 520), ticks=12)
    assert vision(close.observe(0))["enemy_visible"] == 0


@pytest.mark.parametrize("cmd", ["ATTACK", "Q", "W"])
def test_bush_offense_temporarily_reveals_caster(cmd):
    from splab.games.lol.arena import Cmd
    g = duel(((0, 245), (0, 520)), delay_ticks=0)
    assert not vision(g.observe(0))["enemy_visible"]
    order(g, 1, Cmd[cmd], (500, 520))
    assert vision(g.observe(0))["enemy_visible"] == 1
    duration = g.snapshot()["players"][1]["reveal_left"]
    assert 1.4 < duration < 2.0
    g.advance((NOOP, NOOP), ticks=60)
    assert vision(g.observe(0))["enemy_visible"] == 0


def test_aa_fails_and_blind_q_and_w_connect():
    from splab.games.lol.arena import Cmd, METRICS
    target = (0, 520)
    for cmd, stat in ((Cmd.ATTACK, "aa_hit"), (Cmd.Q, "q1_hit"), (Cmd.W, "w_hit")):
        g = duel(((0, 245), target), delay_ticks=0)
        obs = g.observe(0)
        assert not vision(obs)["enemy_visible"]
        assert not obs["legal_cmd"][Cmd.ATTACK]
        assert all(obs["legal_cmd"][c] for c in (Cmd.MOVE, Cmd.Q, Cmd.W, Cmd.E, Cmd.R, Cmd.FLASH))
        order(g, 0, cmd, target, ticks=30)
        assert g.stats()[METRICS.index(stat)] == int(cmd != Cmd.ATTACK)
        hp = g.snapshot()["players"][1]["hp"]
        assert (hp < 1000) == (cmd != Cmd.ATTACK)
        if cmd == Cmd.Q:
            for hit in ("q2_hit", "q3_hit"):
                assert not vision(g.observe(0))["enemy_visible"] and g.observe(0)["legal_cmd"][Cmd.Q]
                order(g, 0, cmd, target, ticks=30)
                assert g.stats()[METRICS.index(hit)] == 1


@pytest.mark.parametrize("attacker", [0, 1])
def test_losing_vision_cancels_windup_even_if_enemy_reappears(attacker):
    from splab.games.lol.arena import Cmd, METRICS
    positions = [(0, 0), (0, 300)]
    g = duel(positions if attacker == 0 else positions[::-1], delay_ticks=0)
    order(g, attacker, Cmd.ATTACK)
    assert g.snapshot()["players"][attacker]["aa_windup"] > 0
    order(g, 1-attacker, Cmd.FLASH, (0, 350))
    p = g.snapshot()["players"][attacker]
    assert p["aa_windup"] == p["aa_cd"] == 0
    order(g, 1-attacker, Cmd.MOVE, (0, 300), ticks=15)
    assert vision(g.observe(attacker))["enemy_visible"]
    assert g.stats()[METRICS.index("aa_hit")] == 0


def test_critic_can_locate_a_distant_unseen_enemy_exactly():
    from splab.games.lol.arena import FIELDS
    g = duel(((0, -850), (35, 620)))
    full = g.observe_privileged(0)
    # The never-sighted observer faces north. Its left-hand axis points west.
    fields = FIELDS["privileged_feat"]
    offset = full["privileged_feat"][[fields["enemy_pos_residual_x"], fields["enemy_pos_residual_y"]]]
    np.testing.assert_allclose(300 * offset, [1470, -35], atol=1e-4)
    assert not vision(g.observe(0))["enemy_visible"]


def test_native_restore_across_vision_modes_and_default_schema():
    from splab.games.lol.arena import Batch, OBS_NAMES, load_champion
    order_batch = np.zeros((3, 2, 3), dtype=np.int32)
    implicit, off, fog = [Batch(load_champion("aatrox", **opts), 3, 21, 1) for opts in
                          ({}, {"enable_bushes": False}, {"enable_bushes": True})]
    for _ in range(10):
        for b in (implicit, off, fog):
            b.advance(order_batch)
        assert_bits(implicit.observe(), off.observe())
        assert_bits(implicit.observe_privileged(), off.observe_privileged())
    assert off.observe()["global_feat"].shape[-1] == len(OBS_NAMES["global_feat"])
    off.restore(implicit.state())
    with pytest.raises(ValueError, match="version or size"):
        off.restore(fog.state())
    saved = fog.state()
    before = fog.observe()
    fog.advance(order_batch)
    after = fog.observe()
    fog.restore(saved)
    assert_bits(fog.observe(), before)
    fog.advance(order_batch)
    assert_bits(fog.observe(), after)


def test_live_frame_hides_state_and_preserves_omniscient_replay():
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("lol_web", ROOT / "web/lol/server.py")
    server = module_from_spec(spec)
    spec.loader.exec_module(server)
    g = duel(((0, 0), (0, 520)))
    full = g.snapshot()
    view = server.Match.live_frame(full)
    assert view["bushes"] == full["bushes"]
    assert view["players"][1] == {"visible": False, "champion": "aatrox"}
    assert len(view["delayed"]) == 1 and view["policy"] is None
    assert full["players"][1]["pos"] == (0, 520) and len(full["delayed"]) == 2


def test_uncommitted_sync_offline(tmp_path):
    script = tmp_path / "scripts/sync_5090.sh"
    script.parent.mkdir()
    script.write_bytes((ROOT / "scripts/sync_5090.sh").read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("*.cfg.local\nbuild/\n")
    for path in ("new profile/env.cfg", "new profile/env.cfg.local", "vendor/build/ui.js",
                 "tmp/x", "data/x", "nested/runs/x", "lib/x.so",
                 "x/__pycache__/cache", ".pytest_cache/x"):
        path = tmp_path / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for name in ("ssh", "rsync"):
        trap = tmp_path / "tmp" / name
        trap.write_text("#!/bin/sh\nexit 70\n")
        trap.chmod(0o755)
    proc = subprocess.run(["bash", str(script), "--dry-run", "--uncommitted", "--build"], check=True,
                          env=dict(os.environ, PATH=f"{tmp_path}/tmp:{os.environ['PATH']}"),
                          text=True, capture_output=True)
    assert set(proc.stdout.splitlines()[1:-1]) == {".gitignore", "new profile/env.cfg", "new profile/env.cfg.local",
                                                 "vendor/build/ui.js", "scripts/sync_5090.sh"}


@pytest.mark.gpu
def test_bf16_mixed_league_private_q_resume_and_partial_deployment(tmp_path):
    from splab.games.lol.adapter import Adapter
    from splab.games.lol.replays import Pilot, load_model
    from splab.provenance import load, read_json
    from splab.run import run

    cfg, _ = load_profile(SMOKE)
    assert cfg.environment.enable_bushes and cfg.train.bf16 and cfg.run.device == "cuda"
    assert cfg.selfplay.league_mode == "mixed_league" and cfg.selfplay.cf_regret_weight == .05
    assert cfg.selfplay.surrogate == "ripo" and cfg.selfplay.magnet_mode.startswith("emagnet")
    assert torch.cuda.is_bf16_supported()
    for update in (1, 2):
        assert run(cfg, tmp_path, update, None, resume=update > 1) == 0
        journal = read_json(tmp_path / "state.json")
        assert journal["update"] == update
        row = journal["last_metric"]
        assert all(np.isfinite(row[k]) for k in ("loss", "cf_regret_loss", "command_value_loss"))
        assert row["command_value_loss"] > 0
    training = load(tmp_path / journal["active"]["main"])
    assert training["critic"]["command_value.weight"].abs().max() > 0
    payload = load(tmp_path / "latest.pt")
    assert "critic" not in payload and all("command_value" not in k for k in payload["model"])
    pilot = Pilot(load_model(payload, "cuda"), "cuda", 19, temperature=0, bf16=True)
    adapter = Adapter(cfg, "cuda")
    with closing(adapter.session(1, 19)) as deployed:
        assert not deployed.observe(training=True).private
        g = duel(((0, 0), (0, 520)))
        partial = g.observe(0)
        assert not vision(partial)["enemy_visible"]
        assert partial.keys() == deployed.observe().public.keys()
        cmd, _ = pilot.command(partial)
        assert partial["legal_cmd"][cmd[0]]
    with pytest.raises(ValueError, match="search"):
        replace(cfg, selfplay=replace(cfg.selfplay, search_mode="sm_mcts")).validate()
