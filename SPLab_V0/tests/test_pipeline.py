"""Ordering and padding invariants for shuffled and recurrent learner minibatches."""

import json
import numpy as np
import pytest
import torch

from splab.games.base import Observation, RolloutFrames, frame_rows


def test_frame_rows_preserve_padded_time_seat_order():
    rng = np.random.default_rng(73)
    frames = RolloutFrames(Observation(
        {"fixed": rng.integers(8, size=(4, 2)), "events": rng.integers(8, size=(4, 2, width, 3))},
        {"critic": rng.normal(size=(4, 1)).astype(np.float32)},
    ) for width in (1, 7, 3))
    times = np.array([[2, 0, 2], [0, 2, 0]])
    seats = np.broadcast_to([1, 0, 3], times.shape)
    with pytest.raises(ValueError, match="fixed-width field events"):
        frame_rows(frames, times, seats, "cpu")
    public, private = frame_rows(frames, times, seats, "cpu", padded=("events", 2))
    assert public["events"].shape == (2, 3, 2, 3, 3)
    for i in np.ndindex(times.shape):
        frame, row = frames[times[i]], seats[i]
        source = frame.public["events"][row]
        padded = np.pad(source, ((0, 0), (0, 3 - source.shape[1]), (0, 0)))
        torch.testing.assert_close(public["events"][i], torch.from_numpy(padded))
        torch.testing.assert_close(public["fixed"][i], torch.from_numpy(frame.public["fixed"][row]))
        torch.testing.assert_close(private["critic"][i], torch.from_numpy(frame.private["critic"][row]))


@pytest.mark.native_lol
def test_frozen_roster_reuses_immutable_weights_across_resets(tmp_path, monkeypatch):
    from dataclasses import replace
    from splab.core import trainer as training
    from splab.core.league import Opponent
    from splab.profiles import load_profile
    from splab.provenance import save

    config, _ = load_profile("configs/checks/lol_smoke")
    trainer = training.Trainer(replace(config, run=replace(config.run, device="cpu"),
                                       selfplay=replace(config.selfplay, active_opponents=2)), tmp_path)
    a, b, c = (Opponent(tmp_path / f"{key}.pt", 1.) for key in "abc")
    for opponent in (a, b, c):
        save(opponent.file, trainer.policy())
    reads = []
    load = training.load

    def counted(path):
        reads.append(path)
        return load(path)

    monkeypatch.setattr(training, "load", counted)
    _, first = trainer.roster((a, b))
    trainer.reset("next-role", 42, None)
    _, second = trainer.roster((a, c))
    assert first[1] is second[1]
    trainer.roster((b,))
    assert reads == [a.file, b.file, c.file, b.file]


@pytest.mark.native_lol
def test_lol_persistent_rollouts_complete_games_and_render_dashboards(tmp_path):
    from dataclasses import replace
    from splab.plotting import plot_run
    from splab.profiles import load_profile
    from splab.provenance import read_json
    from splab.run import run

    base, _ = load_profile("configs/checks/lol_smoke")
    cfg = replace(base,
                  environment=replace(base.environment, games=8, limit=12.0),
                  train=replace(base.train, rollout_steps=64, bptt=32, minibatch=128, bf16=False),
                  selfplay=replace(base.selfplay, league_mode="mixed_league", generation_updates=2,
                                   snapshot_every=2, active_opponents=2),
                  run=replace(base.run, device="cpu", snapshot_every=3, eval_every=0, auto_plot=True)).validate()
    out = tmp_path / "lol_persist"
    assert run(cfg, out, 9, None) == 0
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    main_rows = [r for r in rows if r["phase"] == "main"]
    assert sum(r["episodes"] for r in main_rows) > 0, "LoL persistent streams must finish real duels"
    assert any("kill_rate" in r and "duration" in r and "cmd_move_share" in r for r in main_rows)
    assert all({"actor_value_bce", "env_steps_per_sec", "sgd_completion", "cond_entropy_move",
                "aux_belief_loss", "aux_hp_loss"} <= r.keys() for r in main_rows)
    plot_run(out)
    for name in ("training.png", "tactics.png", "league.png"):
        path = out / "plots" / name
        assert path.is_file() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert read_json(out / "state.json")["update"] == 9


@pytest.mark.native_cr
def test_cr_rollout_metrics_and_dashboards(tmp_path):
    from dataclasses import replace
    from splab.plotting import plot_run
    from splab.profiles import load_profile
    from splab.run import run

    base, _ = load_profile("configs/checks/cr_smoke")
    cfg = replace(base,
                  environment=replace(base.environment, games=2, threads=2),
                  train=replace(base.train, minibatch=32, bf16=False, cuda_graph=False),
                  selfplay=replace(base.selfplay, league_mode="mixed_league", generation_updates=2,
                                   snapshot_every=2, active_opponents=2),
                  run=replace(base.run, device="cpu", snapshot_every=1, eval_every=0, auto_plot=True)).validate()
    out = tmp_path / "cr_metrics"
    assert run(cfg, out, 2, None) == 0
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    first = rows[0]
    assert first["episodes"] == 2
    assert {"active_wait", "elixir8_fraction", "at_cap", "draw_rate", "env_steps_per_sec",
            "cond_entropy_cmd", "norm_entropy_pos", "match_duration_s", "card_plays", "sgd_completion"} <= first.keys()
    assert len(first["card_plays"]) == 8
    assert 0 <= first["norm_entropy_pos"] <= 1
    plot_run(out)
    for name in ("training.png", "tactics.png", "league.png"):
        path = out / "plots" / name
        assert path.is_file() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
