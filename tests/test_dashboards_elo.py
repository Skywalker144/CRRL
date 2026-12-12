"""Checkpoint evaluation and monitoring regression tests."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crrl import elo_tracker, evaluation
from crrl.config import SelfPlay
from crrl.core.league import OpponentPool
from crrl.games.base import MatchResult, Observation, PolicyOutput, Transition
from crrl.games.cr.catalog import CLASSIC6, CLASSIC_DECKS
from crrl.games.cr.parallel import OpeningPlan
from crrl.plotting import plot_run
from crrl.provenance import read_json, save, write_json
from crrl.run import evaluate_trainer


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
    assert latest["empirical_worst_response_adv"] == pytest.approx(0.375)
    assert latest["evaluated_opponents"] == 4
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


def test_match_keeps_sampling_on_physical_seats_and_reuses_reverse_cache(tmp_path, monkeypatch):
    draws = []

    class Session:
        def check_paired_opening(self):
            pass

        def observe(self):
            return Observation({"seat": np.arange(4) % 2}, {})

        def step(self, actions):
            score = .5 + .5 * (actions[::2, 0] - actions[1::2, 0])
            return Transition(np.ones(2, bool), score, np.zeros(4))

        def close(self):
            pass

    def act(skill, obs, generator, temperature, *, uniforms, graph_rows):
        draws.extend(zip(obs["seat"].tolist(), uniforms[:, 0].tolist()))
        return PolicyOutput((uniforms[:, :1] < skill).long(), None, None)

    runtime = {"implementation": "current", "packer": {"backend": "native"}}
    adapter = SimpleNamespace(device=torch.device("cpu"), head_names=("cmd",), max_steps=1,
                              config=SimpleNamespace(environment=SimpleNamespace(deck="xbow")),
                              evaluation_identity=lambda: runtime, act=act,
                              session=lambda *args, **kwargs: Session(), drop_actors=lambda models: None)
    monkeypatch.setattr(evaluation, "opening_plan", lambda *args: OpeningPlan((37,), (((), ()),)))
    monkeypatch.setattr(evaluation, "load_entrant", lambda _, entrant: entrant["skill"])
    left, right, original = (tmp_path / name for name in ("latest.pt", "other.pt", "original.pt"))
    save(left, {"skill": 1.0})
    save(right, {"skill": 0.0})
    original.write_bytes(left.read_bytes())
    cache = tmp_path / "cache"
    old_key = dict(entrants=sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in (left, right)),
                   runtime=runtime, pairs=1, seed=8, temperature=1.0,
                   opening=vars(evaluation.opening_plan()), version=7)
    old_file = cache / (hashlib.sha256(json.dumps(old_key, sort_keys=True).encode()).hexdigest() + ".json")
    write_json(old_file, MatchResult(0, 2, 0).as_dict())
    digest = evaluation.digest_stream

    def replace_while_hashing(stream):
        result = digest(stream)
        if stream.name == str(left):
            save(left, {"skill": 0.0})
        return result

    monkeypatch.setattr(evaluation, "digest_stream", replace_while_hashing)
    result = evaluation.match(adapter, left, right, pairs=1, seed=8, cache=cache)
    assert result == MatchResult(2, 0, 0)
    assert draws[:2] == draws[2:] == [
        (seat, torch.rand(2, generator=torch.Generator().manual_seed(9 + seat))[0].item())
        for seat in (0, 1)]
    assert evaluation.match(adapter, right, original, pairs=1, seed=8, cache=cache) == result.reversed()
    assert len(draws) == 4 and len(list(cache.glob("*.json"))) == 2
    assert evaluation.match(adapter, left, right, pairs=1, seed=8, cache=cache) == MatchResult(0, 2, 0)
    assert len(draws) == 8 and len(list(cache.glob("*.json"))) == 3
    runtime["packer"] = {"backend": "numpy"}
    assert evaluation.match(adapter, right, original, pairs=1, seed=8, cache=cache) == result.reversed()
    assert len(draws) == 12 and len(list(cache.glob("*.json"))) == 4
    runtime["implementation"] = "new encoder"
    assert evaluation.match(adapter, right, original, pairs=1, seed=8, cache=cache) == result.reversed()
    assert len(draws) == 16 and len(list(cache.glob("*.json"))) == 5


def test_classic6_matchups_follow_the_first_entrant_across_legs(monkeypatch):
    class Session:
        def check_paired_opening(self):
            pass

        def observe(self):
            return Observation({"seat": np.arange(8)}, {})

        def step(self, actions):
            return Transition(np.ones(4, dtype=bool),
                              np.array([1., .5 + .5 * actions[2, 0], 1., .5 + .5 * actions[6, 0]]), np.zeros(8))

        def close(self):
            pass

    a, b = CLASSIC_DECKS["hog-cycle"], CLASSIC_DECKS["log-bait"]
    monkeypatch.setattr(evaluation, "opening_plan", lambda *args: OpeningPlan((37, 38), ((a, b), (b, a))))
    monkeypatch.setattr(evaluation, "load_entrant", lambda _, entrant: entrant)
    adapter = SimpleNamespace(device=torch.device("cpu"), head_names=("cmd",), max_steps=1,
                              config=SimpleNamespace(environment=SimpleNamespace(deck="classic6")),
                              act=lambda skill, *_, **kw: PolicyOutput(torch.full((4, 1), skill), None, None),
                              session=lambda *args, **kwargs: Session(), drop_actors=lambda models: None)
    result = evaluation.match(adapter, 1, 0, pairs=2, seed=8)
    expected = {
        "hog-cycle/log-bait": dict(wins=1, draws=1, losses=0),
        "log-bait/hog-cycle": dict(wins=1, draws=0, losses=1),
    }
    assert result == MatchResult(2, 1, 1, expected)
    swapped = result.reversed()
    assert swapped == MatchResult(1, 1, 2, {
        "hog-cycle/log-bait": dict(wins=1, draws=0, losses=1),
        "log-bait/hog-cycle": dict(wins=0, draws=1, losses=1),
    })
    assert swapped == evaluation.match(adapter, 0, 1, pairs=2, seed=8)
    assert swapped.reversed() == result
    one = MatchResult(1, 0, 0, {"hog-cycle/log-bait": dict(wins=1, draws=0, losses=0)})
    assert one.reversed() == MatchResult(0, 0, 1, {"log-bait/hog-cycle": dict(wins=0, draws=0, losses=1)})
    assert one.reversed().reversed() == one


def test_unequal_leg_lengths_keep_separate_physical_rng_streams():
    seen = {}

    class Arena:
        steps = 0

        def observe(self):
            return Observation({"index": np.arange(12)}, {})

        def step(self, orders):
            self.steps += 1
            done = np.array([1, 0, 0, 0, 1, 1], bool)
            return Transition(done if self.steps == 1 else ~done, np.full(6, .5), np.zeros(12))

    arena = Arena()

    def act(model, obs, generator, temperature, *, uniforms, graph_rows):
        for index, u in zip(obs["index"], uniforms, strict=True):
            seen[arena.steps, index] = u
        return PolicyOutput(torch.zeros((len(uniforms), 1)), None, None)

    evaluation._play(SimpleNamespace(head_names=("cmd",), max_steps=2, act=act), (0, 1), arena, 3, 81, 1.)
    for leg, surviving in enumerate(([1, 2], [0])):
        for seat in range(2):
            stream = torch.Generator().manual_seed(82 + seat)
            for step, games in enumerate((range(3), surviving)):
                expected = torch.rand((len(games), 2), generator=stream)
                actual = torch.stack([seen[step, 6 * leg + 2 * game + seat] for game in games])
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_pool_summary_uses_smoothed_played_members(tmp_path):
    pool = OpponentPool(SelfPlay(pfsp_ema_alpha=0.25), tmp_path)
    pool.history = ["a.pt", "b.pt", "unplayed.pt"]
    assert pool.summary() == {}
    pool.record("a.pt", 1.0)
    pool.record("a.pt", 0.5)
    pool.record("b.pt", 0)
    assert pool.summary() == pytest.approx(dict(pfsp_mean=(0.59375 + 0.375) / 2, pfsp_min=0.375))


@pytest.mark.parametrize(("mode", "deck", "rich"),
                         [("uniform_fsp", "xbow", False), ("mixed_league", "pekka-bridge", True)])
def test_dashboard_suite(tmp_path, mode, deck, rich):
    metrics = dict(loss=0.61, value_bce=0.59, aux_loss=0.35, episodes=8, decisions=2048,
                   sample_seconds=1.8, train_seconds=0.9, entropy_cmd=0.7, anchor_kl=0.02)
    if rich:
        metrics.update(actor_value_bce=0.59, emagnet_kl=0.1, emagnet_kl_cmd=0.05,
                       cond_entropy_cmd=1.0, sgd_completion=0.75, pfsp_mean=0.6, pfsp_score=0.5)
        cards = CLASSIC_DECKS[deck]
        metrics.update(phase="main", card_plays={name: i for i, name in enumerate(cards, 1)},
                       norm_entropy_pos=0.9, aux_cycle_acc=0.8, aux_hand_acc=0.9, aux_elixir_mae=0.7,
                       match_duration_s=178, draw_rate=0.07, elixir_at_play=7.2, active_wait=0.8,
                       aux_hand_acc_rev4=0.95, aux_cycle_acc_rev8=0.98,
                       cap_wait_paid_rate=0.2, cap_wait_loss=0.0001, ent_pos_spell=0.9)
        metrics.update({f"card_ent_{name}": i / 8 for i, name in enumerate(cards, 1)})
        write_json(elo_tracker.history_path(tmp_path), dict(timeline=[
            dict(update=0, global_elo=1000.0),
            dict(update=2, global_elo=1035.0, restricted_gap=0.0, worst_response_adv=0.1,
                 hist_mean_score=0.51, hist_min_score=0.4, hardest_update=0),
        ]))
    update = dict(Bot=dict(wins=3, draws=2, losses=1, score=4 / 6),
                  Initial=dict(wins=1, draws=0, losses=5, score=1 / 6, checkpoint="main/u00000000-id.pt"))
    write_json(tmp_path / "evaluation" / "update-00000002.json", update)
    write_json(tmp_path / "config.json", dict(environment=dict(deck=deck), selfplay=dict(league_mode=mode)))
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(dict(metrics, update=u)) + "\n" for u in range(1, 15)))
    plot_run(tmp_path)
    assert set(path.name for path in (tmp_path / "plots").glob("*.png")) == {
        "evaluation.png", "training.png", "tactics.png", *({"league.png"} if mode == "mixed_league" else set()),
    }
    for path in (tmp_path / "plots").glob("*.png"):
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_multideck_dashboard_uses_directed_reports_and_reveal_support(tmp_path, monkeypatch):
    from crrl import plotting

    write_json(tmp_path / "config.json", {"environment": {"deck": "classic6"}})
    evaluation_dir = tmp_path / "evaluation"
    write_json(evaluation_dir / "update-00000003.json", {
        "ScriptedBot": {"deck_results": {"hog-cycle/log-bait": dict(wins=2, draws=0, losses=0)}},
    })
    metrics = tmp_path / "metrics.jsonl"
    coarse = dict(update=1, aux_deck_acc_rev0_3=0.5, aux_deck_acc_rev4_7=0.7, aux_deck_acc_rev8_8=1.0)
    metrics.write_text(json.dumps(coarse) + "\n")
    render = plotting.figure
    directed = False

    def inspect_figure(path, plot):
        if path.name != "multideck.png":
            return

        def check(plt):
            fig = plot(plt)
            script, heatmap, score, cap, aux, *_ = fig.axes
            pending = "Awaiting directed multideck evaluation"
            if directed:
                assert "Update 2 · ScriptedBot" in heatmap.get_title(loc="left")
                assert len(heatmap.texts) == 36
                assert heatmap.get_xticklabels()[0].get_text().endswith("58%")
                assert heatmap.get_yticklabels()[1].get_text().endswith("8%")
                assert len(script.get_legend().get_texts()) == 6
                np.testing.assert_allclose([line.get_ydata()[0] for line in script.lines[:6]],
                                           [1, *([0.5 / 6] * 5)])
                np.testing.assert_array_equal(score.lines[0].get_ydata(), [0.75])
                np.testing.assert_array_equal(cap.lines[0].get_ydata(), [0.125])
                assert len(aux.get_legend().get_texts()) == 5
            else:
                assert [text.get_text() for text in script.texts] == [pending]
                assert [text.get_text() for text in heatmap.texts] == [pending]
                assert len(aux.get_legend().get_texts()) == 3
            return fig

        render(path, check)

    monkeypatch.setattr(plotting, "figure", inspect_figure)
    plot_run(tmp_path)
    matchup_results = {}
    for i, own in enumerate(CLASSIC6):
        for j, enemy in enumerate(CLASSIC6):
            matchup_results[f"{own}/{enemy}"] = dict(
                wins=2 * (i == 0), draws=2 * (i > 0 and j == 0), losses=2 * (i > 0 and j > 0))
    write_json(evaluation_dir / "update-00000002.json", {
        "OtherBot": {"matchup_results": {"hog-cycle/log-bait": dict(wins=0, draws=0, losses=2)}},
        "ScriptedBot": {"matchup_results": matchup_results},
    })
    fine = dict(update=2, deck_score={"hog-cycle": 0.75}, deck_at_cap={"hog-cycle": 0.125})
    fine.update({f"aux_deck_acc_rev{suffix}": 0.6 for suffix in ("0", "1", "2", "3", "4p")})
    metrics.write_text(json.dumps(coarse) + "\n" + json.dumps(fine) + "\n")
    directed = True
    plot_run(tmp_path)
    assert (tmp_path / "plots" / "multideck.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_evaluation_only_dashboard(tmp_path):
    write_json(elo_tracker.history_path(tmp_path), dict(timeline=[dict(update=0, global_elo=1000.0)]))
    plot_run(tmp_path)
    assert (tmp_path / "plots" / "evaluation.png").is_file()


def test_league_bot_chart_labels_half_draw_score(tmp_path, monkeypatch):
    from crrl import plotting

    write_json(tmp_path / "evaluation" / "update-00000001.json",
               {"Bot": dict(wins=1, draws=2, losses=1, score=.5)})

    def inspect_figure(path, render):
        plt = plotting.pyplot()
        fig = render(plt)
        try:
            title = fig.axes[0].get_title(loc="left")
            assert "Score" in title
            np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), [.5])
        finally:
            plt.close(fig)

    monkeypatch.setattr(plotting, "figure", inspect_figure)
    plotting.plot_league(tmp_path, [{"update": 1}])




def test_cr_monitoring_legal_entropy_schedule_and_play_counts():
    from crrl.games.cr.adapter import Adapter

    adapter = Adapter.__new__(Adapter)
    adapter.deck = ("Fireball", "Log", "Knight", "Tesla", "Xbow", "Archer", "Skeletons", "IceSpirits")
    adapter._card_names = ("", *adapter.deck)
    adapter._card_ids = {n: i for i, n in enumerate(adapter._card_names) if n}
    adapter._card_family = np.array([-1, 2, 2, 0, 1, 1, 0, 0, 0])
    adapter.config = SimpleNamespace(selfplay=SelfPlay(prior_mode="game_default", prior_decay_updates=10))
    mask = torch.tensor([[[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0]]], dtype=torch.bool)
    cards = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
    tree = adapter.distribution(torch.zeros(1, 5), torch.zeros(1, 4, 3), mask)
    measured = adapter.extra_metrics(tree, {"own_deck": torch.as_tensor(cards[:1]), "hand_to_deck": torch.arange(4)[None, :]}, None)
    for name in ("norm_entropy_pos", "card_ent_Fireball", "card_ent_Knight", "ent_pos_spell", "ent_pos_troop"):
        assert measured[name].numerator / measured[name].support == pytest.approx(1.0)
    assert measured["card_ent_Log"].support == 0
    model, ema = (SimpleNamespace(slot_floor=torch.zeros(())) for _ in range(2))
    adapter.prepare_update(model, 5)
    adapter.prepare_update(ema, 5)
    assert adapter.schedule_metrics(model, 5) == pytest.approx(
        dict(prior_cmd_alpha=0.0075, prior_slot_alpha=0.0125, prior_pos_alpha=0.000669873, slot_floor=0.01))

    scalars = np.array([[0.0, 0.8, 0.2], [0.0, 1.0, 0.0]], np.float32)
    pub = dict(own_deck=cards, hand_to_deck=np.tile(np.arange(4), (2, 1)), scalars=scalars, mask=np.ones((2, 4), bool))
    rollout = SimpleNamespace(active=np.ones((1, 2), bool), done=np.ones((1, 2), bool),
                              actions=np.array([[[1, 0], [2, 0]]]),
                              frames=[Observation(pub, {}, at_cap=np.array([False, True]))])
    stats = adapter.rollout_metrics(rollout)
    assert stats["match_duration_s"] == 0.25
    assert stats["elixir_at_play"] == pytest.approx(8.0)
    assert stats["card_plays"] == dict.fromkeys(adapter.deck, 0.0) | {"Fireball": 0.5, "Log": 0.5}
    assert stats["family_spell_share"] == 1.0


def test_cr_auxiliary_monitoring():
    from crrl.games.cr.adapter import Adapter

    adapter = Adapter.__new__(Adapter)
    adapter.device = "cpu"
    adapter._candidate_ids = torch.arange(1, 9)
    adapter._active_cards = torch.ones(8, dtype=torch.bool)
    cycle_classes = np.array([[0, 0, 0, 0, 1, 2, 3, -100]])
    cycle = torch.nn.functional.one_hot(torch.from_numpy(cycle_classes).clamp_min(0), 5).float() * 10
    cycle[0, -1, 0] = -10
    cycle = torch.nn.functional.pad(cycle, (1, 0))
    resource = torch.zeros((1, 3), requires_grad=True)
    pred = SimpleNamespace(aux=(resource, cycle, torch.zeros(1, 1, 2), torch.zeros(1, 1, 8)))
    targets = dict(aux_resource_diff=np.array([[0.2, 0, 0]], np.float32), aux_resource_future_valid=np.array([True]),
                   aux_enemy_cycle=cycle_classes, aux_enemy_revealed=np.arange(1, 9)[None, :],
                   aux_future_lanes=np.zeros((1, 1, 2), np.float32), aux_future_lanes_valid=np.ones((1, 1), bool),
                   aux_future_spatial=np.zeros((1, 1, 1), np.int8), aux_future_spatial_valid=np.ones(1, bool))
    targets = {key: val[:, None] for key, val in targets.items()}
    targets["enemy_deck_columns"] = np.arange(8)[None, :]
    loss = adapter.auxiliary(pred, {}, targets, (np.array([0]), np.array([0])), slice(None))
    assert loss.requires_grad and torch.isfinite(loss)
    values = adapter.last_aux_metrics
    for name, support in (("aux_cycle_acc", 7), ("aux_hand_acc", 1),
                          ("aux_cycle_acc_rev8", 7), ("aux_hand_acc_rev4", 1)):
        assert values[name].numerator == values[name].support == support
    assert values["aux_elixir_mae"] == pytest.approx(2.0)




def test_saved_state_allows_observation_cadence_but_guards_semantics(tmp_path):
    from dataclasses import replace
    from crrl.profiles import load_profile
    from crrl.run import saved_state

    cfg, _ = load_profile("configs/cr_xbow_v4_pfsp")
    silent = replace(cfg, run=replace(cfg.run, snapshot_every=100, eval_every=0, auto_plot=False))
    write_json(tmp_path / "config.json", silent.serializable())
    write_json(tmp_path / "state.json", {"update": 925})
    assert saved_state(tmp_path, cfg)["update"] == 925
    moved = replace(cfg, environment=replace(cfg.environment, threads=cfg.environment.threads + 1))
    assert saved_state(tmp_path, moved)["update"] == 925
    for bad in (
        replace(cfg, environment=replace(cfg.environment, games=cfg.environment.games + 1)),
        replace(cfg, environment=replace(cfg.environment, deck="classic6")),
        replace(cfg, train=replace(cfg.train, minibatch=cfg.train.minibatch * 2)),
        replace(cfg, train=replace(cfg.train, cuda_graph=not cfg.train.cuda_graph)),
        replace(cfg, train=replace(cfg.train, compact_learner_entities=not cfg.train.compact_learner_entities)),
        replace(cfg, run=replace(cfg.run, seed=cfg.run.seed + 1)),
        replace(cfg, run=replace(cfg.run, eval_pairs=cfg.run.eval_pairs + 8)),
        replace(cfg, train=replace(cfg.train, lr=cfg.train.lr * 2)),
    ):
        with pytest.raises(ValueError, match="configuration differs"):
            saved_state(tmp_path, bad)
