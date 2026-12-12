from dataclasses import replace

import numpy as np
import pytest

from crrl.config import Config, Environment, Network, Run, SelfPlay, Train
from crrl.core.p2sro import P2SRORunner
from crrl.games.base import MatchResult
from crrl.provenance import load, read_json, write_json


class RPS:
    live_opponents = frozenset()

    def retire_scope(self, _):
        pass

    def checkpoint_committed(self):
        pass

    def __init__(self):
        self.update, self.move = 0, 0
        self.payoffs = np.array([[.5, 0, 1], [1, .5, 0], [0, 1, .5]])
        self.config = Config(Environment(), Network(), replace(
            SelfPlay(), league_mode="p2sro", pipeline_levels=2, pipeline_refresh_updates=1,
            pipeline_eval_pairs=1, oracle_min_updates=2, oracle_max_updates=2, oracle_patience=2),
            Train(), Run(device="cpu"))

    def reset(self, scope, seed, weights):
        self.update = 0
        self.move = 0 if weights is None else load(weights)["move"]

    def restore(self, state):
        self.update, self.move = state["update"], state["policy"]["move"]

    def state(self):
        return dict(update=self.update, policy=self.policy())

    def policy(self, *, update=None):
        return dict(move=self.move, update=self.update if update is None else update)

    def train(self, opponents):
        self.update += 1
        moves = [load(member.file)["move"] for member in opponents]
        self.move = int(np.argmax(self.payoffs[:, moves] @ [member.weight for member in opponents]))
        return dict(loss=0.0)

    def play(self, left, right, pairs, seed):
        a, b = load(left)["move"], load(right)["move"]
        score = self.payoffs[a, b]
        return MatchResult(2 * pairs * int(score == 1), 2 * pairs * int(score == .5), 2 * pairs * int(score == 0))


def test_p2sro_transaction_and_higher_oracle(tmp_path, monkeypatch):
    runner = P2SRORunner(RPS(), tmp_path)
    runner.initialize()
    first = runner.step()
    assert first["level"] == 0 and runner.state["cursor"] == 1
    assert len(runner.target()["paths"]) == 2
    assert len(runner.target()["win_rates"]) == 2
    committed = read_json(runner.journal)
    def crash():
        raise RuntimeError("crashed before journal")
    monkeypatch.setattr(runner, "commit", crash)
    with pytest.raises(RuntimeError, match="crashed"):
        runner.step()
    assert read_json(runner.journal) == committed

    restored = P2SRORunner(RPS(), tmp_path)
    restored.reconcile()
    assert restored.state == committed
    assert restored.step()["level"] == 1
    assert restored.step()["population"] == 2
    assert restored.state["levels"][0]["id"] == 1
    admission, = restored.state["admissions"]
    assert admission["eval_protocol"] == 2
    assert len({admission[k + "_seed"] for k in ("target", "assess", "admit")}) == 3
    assert admission["admit_games"] == admission["assess_games"] == 2
    assert restored.state["matches"][0]["seed"] == admission["admit_seed"]
    assert restored.deployment()["update"] == 3
    assert restored.state["nash"]["duality_gap"] < 1e-7
    matrix = np.asarray(restored.state["win_rates"])
    np.testing.assert_allclose(matrix + matrix.T, 1)


def test_p2sro_resume_accepts_publication_options_only(tmp_path):
    oracle = RPS()
    runner = P2SRORunner(oracle, tmp_path)
    runner.initialize()
    committed = runner.step()["update"]
    oracle.config = replace(oracle.config, run=replace(oracle.config.run, auto_plot=True, snapshot_every=5))
    runner.reconcile()
    assert runner.state["update"] == committed
    oracle.config = replace(oracle.config, run=replace(oracle.config.run, seed=123))
    with pytest.raises(ValueError, match="journal does not match"):
        runner.reconcile()


def test_p2sro_legacy_panel_and_local_counts(tmp_path):
    runner = P2SRORunner(RPS(), tmp_path)
    runner.initialize()
    runner.step()
    journal = read_json(runner.journal)
    journal["levels"][1]["updates"] = 1
    write_json(runner.journal, journal)
    with pytest.raises(ValueError, match="oracle update"):
        runner.reconcile()
    del journal["eval_protocol"]
    for level in journal["levels"]:
        del level["updates"]
    write_json(runner.journal, journal)
    runner.reconcile()
    assert [level["updates"] for level in runner.state["levels"]] == [1, 0]
    assert runner.panel_seed("assess") == runner.panel_seed("admit") == 0x5031
    assert runner.panel_seed("target") == 0x504
    runner.step()
    runner.step()
    assert runner.state["admissions"][0]["eval_protocol"] == 1
    runner.reconcile()
    assert runner.state["levels"][0]["updates"] == 1
    assert runner.state["levels"][0]["fixed_updates"] == 0
