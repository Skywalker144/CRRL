"""Checkpoint evaluation and monitoring regression tests."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from splab import elo_tracker, evaluation
from splab.config import SelfPlay
from splab.core.league import OpponentPool
from splab.games.base import MatchResult, Observation
from splab.plotting import plot_run
from splab.provenance import read_json, write_json
from splab.run import evaluate_trainer


def test_stratified_history():
    prior = range(8)
    assert elo_tracker.select_stratified_history(prior) == list(prior)
    prior = list(range(0, 2000, 10))
    selected = elo_tracker.select_stratified_history(prior)
    assert selected == elo_tracker.select_stratified_history(prior)
    assert selected == sorted(set(selected)) and len(selected) == 8
    assert selected[0] == prior[0] and selected[-2:] == prior[-2:]
    assert any(0 < update < 500 for update in selected)
    assert any(500 < update < 1900 for update in selected)


def snapshots(output, updates):
    folder = output / "checkpoints"
    folder.mkdir()
    files = {u: folder / f"update-{u:08d}.pt" for u in updates}
    for path in files.values():
        path.touch()
    return files


def test_elo_backfill_and_sparse_nash(tmp_path, monkeypatch):
    files = snapshots(tmp_path, [0, 1, 2, 4, 6, 8])
    calls, matrices = [], []

    def match(adapter, left, right, *, cache, **kwargs):
        assert cache == tmp_path / "match-cache"
        calls.append((left, right))
        return MatchResult(0, 1, 3) if right == files[1] else MatchResult(3, 1, 0)

    solve = elo_tracker.solve_symmetric_nash

    def record_rates(rates):
        matrices.append(rates.copy())
        return solve(rates)

    monkeypatch.setattr(elo_tracker, "match", match)
    monkeypatch.setattr(elo_tracker, "solve_symmetric_nash", record_rates)
    trainer = SimpleNamespace(adapter=object(), config=SimpleNamespace(run=SimpleNamespace(eval_every=2, eval_pairs=2)))
    assert elo_tracker.update_elo_history(trainer, tmp_path, 4, {"update": 4})
    assert elo_tracker.backfill_elo_history(trainer, tmp_path, committed_update=6)
    assert not elo_tracker.backfill_elo_history(trainer, tmp_path, committed_update=6)
    assert [files[u] for u in (4, 2, 6)] == list(dict.fromkeys(left for left, _ in calls))
    assert len(calls) == 9
    report = read_json(elo_tracker.history_path(tmp_path))
    assert report["updates"] == [0, 1, 2, 4, 6]
    assert report["elo_by_update"]["0"] == 1000.0
    assert [entry["update"] for entry in report["timeline"]] == [0, 2, 4, 6]
    assert report["matches"]["6:1"] == dict(wins=0, draws=1, losses=3, games=4)
    latest = report["timeline"][-1]
    assert latest["global_elo"] == report["elo_by_update"]["6"]
    assert latest["hist_mean_score"] == pytest.approx((3 * 0.875 + 0.125) / 4)
    assert latest["hist_min_score"] == pytest.approx(0.125)
    assert latest["hardest_update"] == 1
    assert latest["worst_response_adv"] == pytest.approx(0.375)
    assert 0 <= latest["restricted_gap"] < 1e-7
    rates = matrices[-1]
    np.testing.assert_array_equal(np.diag(rates), np.full(5, 0.5))
    np.testing.assert_array_equal(rates + rates.T, np.ones((5, 5)))
    expected = 1 / (1 + 10 ** ((report["elo_by_update"]["1"] - 1000) / 400))
    assert rates[0, 1] == pytest.approx(expected)
    assert rates[4, 1] == 0.125


def test_periodic_evaluation_reuses_matching_benchmark_path(tmp_path, monkeypatch):
    files = snapshots(tmp_path, [0, 1, 2])
    calls = []

    def match(adapter, left, right, *, cache, **kwargs):
        assert left == files[2]
        assert cache == tmp_path / "match-cache"
        calls.append(right)
        return MatchResult(1, 1, 0)

    monkeypatch.setattr(evaluation, "match", match)
    monkeypatch.setattr(elo_tracker, "match", match)
    trainer = SimpleNamespace(adapter=SimpleNamespace(bots=("Bot",)),
                              config=SimpleNamespace(run=SimpleNamespace(eval_pairs=1)))
    evaluate_trainer(trainer, tmp_path, {"update": 2}, {"Baseline": files[0].relative_to(tmp_path).as_posix()})
    assert calls == ["bot:Bot", files[0], files[1]]
    report = read_json(tmp_path / "evaluation" / "update-00000002.json")
    assert report["Bot"] == dict(wins=1, draws=1, losses=0, score=0.75)
    assert report["Baseline"]["checkpoint"] == files[0].relative_to(tmp_path).as_posix()


def test_pool_summary_uses_smoothed_played_members(tmp_path):
    pool = OpponentPool(SelfPlay(pfsp_ema_alpha=0.25), tmp_path)
    pool.history = ["a.pt", "b.pt", "unplayed.pt"]
    assert pool.summary() == {}
    pool.record("a.pt", 1.0)
    pool.record("a.pt", 0.5)
    pool.record("b.pt", 0)
    assert pool.summary() == pytest.approx(dict(pfsp_mean=(0.59375 + 0.375) / 2, pfsp_min=0.375))


@pytest.mark.parametrize(("game", "mode", "rich"), [
    ("lol", "selfplay", False), ("lol", "stratified_pfsp", True),
    ("cr", "uniform_fsp", False), ("cr", "mixed_league", True),
])
def test_dashboard_suite(tmp_path, game, mode, rich):
    metrics = dict(loss=0.61, value_bce=0.59, aux_loss=0.35, episodes=8, decisions=2048,
                   sample_seconds=1.8, train_seconds=0.9, entropy_cmd=0.7, anchor_kl=0.02)
    if rich:
        metrics.update(actor_value_bce=0.59, emagnet_kl=0.1, emagnet_kl_cmd=0.05,
                       cond_entropy_cmd=1.0, sgd_completion=0.75, pfsp_mean=0.6, pfsp_score=0.5)
        if game == "lol":
            metrics.update(aux_belief_loss=0.3, aux_hp_loss=0.05, cond_entropy_move=3.0, duration=20,
                           r_time_mean=16.0, r_hp_mean=0.3, cmd_move_share=0.7)
        else:
            from splab.games.cr.catalog import CLASSIC_DECKS
            cards = CLASSIC_DECKS["xbow"]
            metrics.update(phase="main", card_plays={name: i for i, name in enumerate(cards, 1)},
                           norm_entropy_pos=0.9, aux_cycle_acc=0.8, aux_hand_acc=0.9, aux_elixir_mae=0.7,
                           match_duration_s=178, draw_rate=0.07, elixir_at_play=7.2, active_wait=0.8,
                           spell_near_unit_Fireball=0.4, spell_near_any_Fireball=0.6, ent_pos_spell=0.9)
            metrics.update({f"card_ent_{name}": i / 8 for i, name in enumerate(cards, 1)})
        write_json(elo_tracker.history_path(tmp_path), dict(timeline=[
            dict(update=0, global_elo=1000.0),
            dict(update=2, global_elo=1035.0, restricted_gap=0.0, worst_response_adv=0.1,
                 hist_mean_score=0.51, hist_min_score=0.4, hardest_update=0),
        ]))
    update = dict(Bot=dict(wins=3, draws=2, losses=1, score=4 / 6),
                  Initial=dict(wins=1, draws=0, losses=5, score=1 / 6, checkpoint="main/u00000000-id.pt"))
    write_json(tmp_path / "evaluation" / "update-00000002.json", update)
    write_json(tmp_path / "config.json", dict(environment=dict(game=game), selfplay=dict(league_mode=mode)))
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(dict(metrics, update=u)) + "\n" for u in range(1, 15)))
    plot_run(tmp_path)
    assert set(path.name for path in (tmp_path / "plots").glob("*.png")) == {
        "evaluation.png", "training.png", "tactics.png", *({"league.png"} if mode == "mixed_league" else set()),
    }
    for path in (tmp_path / "plots").glob("*.png"):
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_evaluation_only_dashboard(tmp_path):
    write_json(elo_tracker.history_path(tmp_path), dict(timeline=[dict(update=0, global_elo=1000.0)]))
    plot_run(tmp_path)
    assert (tmp_path / "plots" / "evaluation.png").is_file()


def test_lol_monitoring_entropy_and_auxiliary():
    from splab.core.action_space import ActionTree, Head
    from splab.games.lol.adapter import Adapter, Cmd

    adapter = Adapter.__new__(Adapter)
    adapter.device = "cpu"
    legal = torch.zeros(1, 11, dtype=torch.bool)
    legal[:, [Cmd.MOVE, Cmd.E]] = True
    distance_active = torch.zeros_like(legal)
    distance_active[:, Cmd.E] = True
    tree = ActionTree.from_logits(torch.zeros(1, 11), legal,
                                  Head(torch.zeros(1, 11, 4), legal),
                                  Head(torch.zeros(1, 11, 4, 5), distance_active, parent=0))
    entropy = adapter.extra_metrics(tree, {}, torch.tensor([[Cmd.E, 0, 0]]))
    for key, size in zip(("cmd", "move", "skill", "dist"), (2, 4, 4, 5)):
        assert entropy[f"cond_entropy_{key}"].item() == pytest.approx(np.log(size))

    pred = SimpleNamespace(aux=tuple(torch.zeros(1, n, requires_grad=True) for n in (2, 2, 2, 11)))
    private = dict(belief_target=torch.zeros(1, 4), belief_cast=torch.zeros(1))
    targets = dict(hp=np.ones((1, 2), np.float32), hp_valid=np.array([False]))
    loss = adapter.auxiliary(pred, private, targets, [0], torch.tensor([True]))
    assert loss.requires_grad and loss.item() == pytest.approx(np.log(11) + 0.5)
    assert not any(v.requires_grad for v in adapter.last_aux_metrics.values())
    assert adapter.last_aux_metrics["aux_hp_loss"].item() == pytest.approx(0.5)


def test_cr_monitoring_legal_entropy_schedule_and_spell_targets():
    from splab.games.cr.adapter import Adapter
    from splab.games.cr.arena import ENTITY

    adapter = Adapter.__new__(Adapter)
    adapter.deck = ("Fireball", "Log", "Knight", "Tesla", "Xbow", "Archer", "Skeletons", "IceSpirits")
    adapter._card_names = ("", *adapter.deck)
    adapter._card_ids = {n: i for i, n in enumerate(adapter._card_names) if n}
    adapter._card_family = np.array([-1, 2, 2, 0, 1, 1, 0, 0, 0])
    adapter._entity_kinds = dict(character=1, tower=2, building=5)
    adapter._entity_flags = dict(alive=1, hidden=32, underground=64)
    adapter._tile_units = 1000
    adapter.config = SimpleNamespace(selfplay=SelfPlay(prior_mode="game_default", prior_decay_updates=10))
    mask = torch.tensor([[[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0]]], dtype=torch.bool)
    cards = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
    tree = adapter.distribution(torch.zeros(1, 5), torch.zeros(1, 4, 3), mask)
    measured = adapter.extra_metrics(tree, {"cards": torch.as_tensor(cards[:1])}, None)
    for name in ("norm_entropy_pos", "card_ent_Fireball", "card_ent_Knight", "ent_pos_spell", "ent_pos_troop"):
        assert measured[name].item() == pytest.approx(1.0)
    assert torch.isnan(measured["card_ent_Log"])
    model, ema = (SimpleNamespace(slot_floor=torch.zeros(())) for _ in range(2))
    adapter.prepare_update(model, 5)
    adapter.prepare_update(ema, 5)
    assert adapter.schedule_metrics(model, 5) == pytest.approx(
        dict(prior_cmd_alpha=0.0075, prior_slot_alpha=0.0125, prior_pos_alpha=0.000669873, slot_floor=0.01))

    scalars = np.array([[0.0, 0.8, 0.2], [0.0, 1.0, 0.0]], np.float32)
    entities = np.zeros((2, 2, len(ENTITY)), dtype=np.int16)
    fields = [ENTITY.index(k) for k in ("kind", "side", "x", "y", "flags")]
    entities[0, 0, fields] = [2, 1, 3200, 500, 1]  # tower within 3.0 but outside 2.5 tiles
    entities[0, 1, fields] = [1, 1, 500, 500, 33]   # hidden enemy at the placement
    entities[1, 0, fields] = [5, 1, 1500, 500, 1]  # placed enemy building within 2.5 tiles
    pub = dict(ent=entities, cards=cards, scalars=scalars, mask=np.ones((2, 4), bool))
    rollout = SimpleNamespace(active=np.ones((1, 2), bool), done=np.ones((1, 2), bool),
                              actions=np.array([[[1, 0], [2, 0]]]), frames=[Observation(pub, {})])
    stats = adapter.rollout_metrics(rollout)
    assert stats["match_duration_s"] == 0.25
    assert stats["elixir_at_play"] == pytest.approx(8.0)
    assert stats["card_plays"] == dict.fromkeys(adapter.deck, 0.0) | {"Fireball": 0.5, "Log": 0.5}
    assert stats["spell_near_enemy_rate"] == 0.0
    assert stats["spell_near_unit_Fireball"] == 0.0 and stats["spell_near_any_Fireball"] == 1.0
    assert stats["spell_near_unit_Log"] == 1.0 and stats["spell_near_any_Log"] == 1.0


def test_cr_auxiliary_monitoring():
    from splab.games.cr.adapter import Adapter

    adapter = Adapter.__new__(Adapter)
    adapter.device = "cpu"
    cycle_classes = np.array([[0, 0, 0, 0, 1, 2, 3, -100]])
    cycle = torch.nn.functional.one_hot(torch.from_numpy(cycle_classes).clamp_min(0), 5).float() * 10
    cycle[0, -1, 0] = -10
    resource = torch.zeros((1, 3), requires_grad=True)
    pred = SimpleNamespace(aux=(resource, cycle, torch.zeros(1, 1, 2), torch.zeros(1, 1, 8)))
    targets = dict(aux_resource_diff=np.array([[0.2, 0, 0]], np.float32), aux_resource_future_valid=np.array([True]),
                   aux_enemy_cycle=cycle_classes,
                   aux_future_lanes=np.zeros((1, 1, 2), np.float32), aux_future_lanes_valid=np.ones((1, 1), bool),
                   aux_future_spatial=np.zeros((1, 1, 1), np.int8), aux_future_spatial_valid=np.ones(1, bool))
    loss = adapter.auxiliary(pred, {}, targets, [0], torch.tensor([True]))
    assert loss.requires_grad and torch.isfinite(loss)
    assert {k: v.item() for k, v in adapter.last_aux_metrics.items()} == pytest.approx(
        dict(aux_cycle_acc=1.0, aux_hand_acc=1.0, aux_elixir_mae=2.0))


@pytest.mark.native_lol
def test_native_lol_resume_backfills_and_renders(tmp_path, monkeypatch):
    from dataclasses import replace
    from splab import run as launcher
    from splab.profiles import load_profile

    cfg, _ = load_profile("configs/checks/lol_smoke")
    cfg = replace(cfg, run=replace(cfg.run, device="cpu", eval_every=1, auto_plot=True))
    output = tmp_path / "run"
    with monkeypatch.context() as legacy:
        legacy.setattr(launcher, "evaluate_trainer", lambda *args: None)
        assert launcher.run(cfg, output, 2, None) == 0
    assert not elo_tracker.history_path(output).exists()
    state, config = ((output / name).read_bytes() for name in ("state.json", "config.json"))
    assert launcher.run(cfg, output, 2, None, resume=True) == 0
    assert (output / "state.json").read_bytes() == state
    assert (output / "config.json").read_bytes() == config
    report = read_json(elo_tracker.history_path(output))
    assert report["updates"] == [0, 1, 2] and len(report["matches"]) == 3
    assert all(result["games"] == 2 for result in report["matches"].values())
    assert (output / "plots" / "evaluation.png").is_file()
    assert (output / "evaluation" / "update-00000001.json").is_file()
    assert (output / "evaluation" / "update-00000002.json").is_file()


def test_saved_state_allows_observation_cadence_but_guards_semantics(tmp_path):
    from dataclasses import replace
    from splab.profiles import load_profile
    from splab.run import saved_state

    cfg, _ = load_profile("configs/cr_xbow_v4_cont")
    silent = replace(cfg, run=replace(cfg.run, snapshot_every=100, eval_every=0, auto_plot=False))
    write_json(tmp_path / "config.json", silent.serializable())
    write_json(tmp_path / "state.json", {"update": 925})
    assert saved_state(tmp_path, cfg)["update"] == 925
    for bad in (
        replace(cfg, run=replace(cfg.run, seed=cfg.run.seed + 1)),
        replace(cfg, run=replace(cfg.run, eval_pairs=cfg.run.eval_pairs + 8)),
        replace(cfg, train=replace(cfg.train, lr=cfg.train.lr * 2)),
    ):
        with pytest.raises(ValueError, match="configuration differs"):
            saved_state(tmp_path, bad)
