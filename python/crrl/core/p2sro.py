"""Game-agnostic Pipeline PSRO with an atomic journal and one resident learner."""

from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np

from ..config import Config
from ..games.base import MatchResult
from ..provenance import load, read_json, save, write_json
from .league import Opponent
from .psro_solver import bradley_terry_elo, solve_projected_replicator_dynamics, solve_symmetric_nash


class Oracle(Protocol):
    config: Config

    def retire_scope(self, scope: str) -> None: ...
    def checkpoint_committed(self) -> None: ...
    def reset(self, scope: str, seed: int, weights: Path | dict | None) -> None: ...
    def restore(self, state: dict) -> None: ...
    def state(self) -> dict: ...
    def policy(self, *, update: int | None = None) -> dict: ...
    def train(self, opponents: tuple[Opponent, ...]) -> dict: ...
    def play(self, left: Path, right: Path, pairs: int, seed: int) -> MatchResult: ...


def expand(matrix, row):
    size = len(matrix)
    result = np.full((size + 1, size + 1), 0.5)
    result[:-1, :-1] = matrix
    result[-1, :-1] = row
    result[:-1, -1] = 1 - result[-1, :-1]
    return result.tolist()


class P2SRORunner:
    def __init__(self, oracle: Oracle, output: Path):
        self.oracle, self.output = oracle, output
        self.config = oracle.config.selfplay
        self.journal = output / "p2sro.json"
        self.state = None
        self.resident = None

    def artifact(self, directory, prefix, value):
        file = f"{directory}/{prefix}-{uuid4().hex}.pt"
        save(self.output / file, value)
        return file

    def initialize(self, weights=None):
        self.oracle.reset("p2sro/bootstrap", self.oracle.config.run.seed, weights)
        first = self.artifact("population", "p0000", self.oracle.policy(update=0))
        self.state = dict(version=1, eval_protocol=2, config=self.oracle.config.serializable(), update=0, elapsed=0.0,
                          cursor=0, slice_updates=0, levels=[], next_id=0,
                          population=[dict(id="p0000", file=first, update=0)], win_rates=[[0.5]],
                          wins=[[0.0]], games=[[0]], matches=[], admissions=[], last_metric=None, target=None)
        self.solve()
        for _ in range(self.config.pipeline_levels):
            self.state["levels"].append(self.spawn())
        self.commit()

    def reconcile(self):
        from ..run import _training_config

        self.state = read_json(self.journal)
        s = self.state
        protocol = s.get("eval_protocol", 1)
        if (s["version"] != 1 or protocol not in (1, 2)
                or (s["last_metric"] is not None and s["last_metric"]["update"] != s["update"])
                or _training_config(s["config"]) != _training_config(self.oracle.config.serializable())
                or len(s["levels"]) != self.config.pipeline_levels
                or not 0 <= s["cursor"] < len(s["levels"])):
            raise ValueError("P2SRO journal does not match this run configuration")
        names = [member["file"] for member in s["population"]]
        for level in s["levels"]:
            names.extend((level["checkpoint"], level["snapshot"], level["best"]))
        if s["target"]:
            names.extend(s["target"]["paths"])
        for file in names:
            if file is not None and not (self.output / file).is_file():
                raise RuntimeError(f"Missing committed P2SRO artifact {file}")
        for level in s["levels"]:
            payload = load(self.output / level["checkpoint"])
            # Legacy journals only carried the local count inside the learner.
            if protocol == 1:
                level.setdefault("updates", payload["update"])
            count = level.get("updates")
            if count != payload["update"] or not level["fixed_updates"] <= count <= s["update"]:
                raise ValueError("P2SRO oracle update differs from journal")
            if hasattr(self.oracle, "validate_state"):
                self.oracle.validate_state(payload, expected_update=count,
                                           expected_scope=f"p2sro/oracle-{level['id']:06d}")
        self.resident = None
        self.publish_population()
        self.prune_training_states()

    def prune_training_states(self):
        checkpoints = {self.output / level["checkpoint"] for level in self.state["levels"]}
        for file in (self.output / "active" / ".checkpoints").glob("o*.pt"):
            if file not in checkpoints:
                file.unlink()
        snapshots = {self.output / file for level in self.state["levels"]
                     for file in (level["snapshot"], level["best"]) if file is not None}
        if self.state["target"]:
            snapshots.update(self.output / file for file in self.state["target"]["paths"])
        for file in (self.output / "active" / "snapshots").glob("o*.pt"):
            if file not in snapshots:
                file.unlink()

    def commit(self):
        write_json(self.journal, self.state)
        self.oracle.checkpoint_committed()

    def publish_population(self):
        s = self.state
        fields = ("update", "population", "win_rates", "prd", "nash", "elo", "matches", "admissions")
        write_json(self.output / "population.json",
                   dict(eval_protocol=s.get("eval_protocol", 1), **{k: s[k] for k in fields}))

    def prd(self, matrix):
        return solve_projected_replicator_dynamics(matrix, exploration_gamma=self.config.prd_exploration_gamma)

    def solve(self):
        s = self.state
        s["prd"] = self.prd(s["win_rates"]).as_dict()
        s["nash"] = solve_symmetric_nash(s["win_rates"]).as_dict()
        s["elo"] = bradley_terry_elo(s["wins"], s["games"]).tolist()

    def spawn(self):
        s, method = self.state, self.config.oracle_init
        key = s["next_id"]
        s["next_id"] += 1
        seed = self.oracle.config.run.seed + key + 1
        members, weights = s["population"], np.asarray(s["prd"]["weights"])
        if method == "prd_sample":
            index = np.random.default_rng(seed).choice(len(members), p=weights)
        elif method == "best":
            index = int(np.argmax(np.asarray(s["win_rates"]) @ weights))
        else:
            index = len(members) - 1
        source = None if method == "scratch" else self.output / members[index]["file"]
        self.oracle.reset(f"p2sro/oracle-{key:06d}", seed, source)
        checkpoint = self.artifact("active/.checkpoints", f"o{key:06d}", self.oracle.state())
        policy = self.artifact("active/snapshots", f"o{key:06d}", self.oracle.policy(update=s["update"]))
        self.resident = key
        return dict(id=key, checkpoint=checkpoint, snapshot=policy, updates=0, fixed_updates=0, evals=[],
                    best=None, best_score=None, best_update=None)

    def panel_seed(self, phase):
        n = len(self.state["population"])
        if self.state.get("eval_protocol", 1) == 1:
            return (0x503 if phase == "target" else 0x5030) + n
        # Reserve adjacent seeds for the opening and both policy samplers.
        return 0x5030 + 16 * n + 4 * ("target", "assess", "admit").index(phase)

    def panels(self, candidate, paths, *, seed):
        return [self.oracle.play(self.output / candidate, self.output / member, self.config.pipeline_eval_pairs, seed)
                for member in paths]

    def target(self):
        s = self.state
        if s["target"] is not None:
            return s["target"]
        index = s["cursor"]
        paths = [member["file"] for member in s["population"]]
        matrix = s["win_rates"]
        weights = s["prd"]["weights"]
        seed = self.panel_seed("target")
        for level in s["levels"][:index]:
            snapshot = level["snapshot"]
            scores = [result.score for result in self.panels(snapshot, paths, seed=seed)]
            matrix = expand(matrix, scores)
            paths.append(snapshot)
        if index:
            weights = self.prd(matrix).weights.tolist()
        s["target"] = dict(paths=paths, weights=weights, win_rates=matrix, seed=seed,
                           pairs_per_opponent=self.config.pipeline_eval_pairs)
        return s["target"]

    def assess(self, level, policy):
        s, cfg = self.state, self.config
        members = [p["file"] for p in s["population"]]
        seed = self.panel_seed("assess")
        panels = self.panels(policy, members, seed=seed)
        level.update(assess_seed=seed, assess_games=sum(p.games for p in panels))
        score = float(np.dot(s["prd"]["weights"], [result.score for result in panels]))
        level["evals"].append(score)
        if level["best_score"] is None or score > level["best_score"]:
            level.update(best=policy, best_score=score, best_update=s["update"])
        steps = level["fixed_updates"]
        if steps >= cfg.oracle_max_updates:
            return "budget"
        if steps < cfg.oracle_min_updates:
            return None
        if score >= cfg.oracle_win_threshold:
            return "threshold"
        recent = level["evals"][-cfg.oracle_patience:]
        if len(recent) == cfg.oracle_patience and max(recent) - min(recent) <= cfg.oracle_stability_tolerance:
            return "stable"
        return None

    def admit(self, level, reason):
        s = self.state
        old = s["population"]
        n = len(old)
        key = f"p{n:04d}"
        policy = self.artifact("population", key, load(self.output / level["best"]))
        seed = self.panel_seed("admit")
        panels = self.panels(policy, [item["file"] for item in old], seed=seed)
        sites = np.arange(n)
        counts = np.array([p.games for p in panels])
        points = np.array([p.wins + .5 * p.draws for p in panels])
        wins, games = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1), dtype=int)
        wins[:-1, :-1], games[:-1, :-1] = s["wins"], s["games"]
        wins[n, sites], wins[sites, n] = points, counts - points
        games[n, sites] = games[sites, n] = counts
        s["matches"].extend(dict(left=key, right=entrant["id"], seed=seed, games=p.games,
                                 wins=p.wins, draws=p.draws, losses=p.losses)
                            for entrant, p in zip(old, panels))
        response = points / counts
        s["admissions"].append(dict(id=key, update=s["update"], oracle_id=level["id"], reason=reason,
                                    eval_protocol=s.get("eval_protocol", 1), target_seed=self.panel_seed("target"),
                                    assess_seed=level["assess_seed"], assess_games=level["assess_games"],
                                    admit_seed=seed, admit_games=int(counts.sum()),
                                    pairs_per_opponent=self.config.pipeline_eval_pairs,
                                    best_update=level["best_update"], oracle_score=level["best_score"],
                                    vs_prd=float(response @ s["prd"]["weights"]),
                                    vs_nash=float(response @ s["nash"]["weights"])))
        old.append(dict(id=key, file=policy, update=level["best_update"]))
        s["win_rates"] = expand(s["win_rates"], response)
        s["wins"], s["games"] = wins.tolist(), games.tolist()
        self.solve()
        self.oracle.retire_scope(f"p2sro/oracle-{level['id']:06d}")
        levels = s["levels"][1:] + [self.spawn()]
        levels[0].update(fixed_updates=0, evals=[], best=None, best_score=None, best_update=None)
        s.update(levels=levels, cursor=0, slice_updates=0, target=None)

    def step(self, elapsed=None):
        s, cfg = self.state, self.config
        cursor = s["cursor"]
        level = s["levels"][cursor]
        target = self.target()
        if self.resident != level["id"]:
            self.oracle.restore(load(self.output / level["checkpoint"]))
            self.resident = level["id"]
        roster = tuple(Opponent(self.output / file, weight) for file, weight in
                       zip(target["paths"], target["weights"]) if weight > 0)
        metric = self.oracle.train(roster)
        s["update"] += 1
        s["slice_updates"] += 1
        level["updates"] += 1
        level["fixed_updates"] += int(cursor == 0)
        level["checkpoint"] = self.artifact("active/.checkpoints", f"o{level['id']:06d}", self.oracle.state())
        rotate = s["slice_updates"] >= cfg.pipeline_refresh_updates
        assess = cursor == 0 and (rotate or level["fixed_updates"] >= cfg.oracle_max_updates)
        admitted = False
        if rotate or assess:
            snapshot = self.artifact("active/snapshots", f"o{level['id']:06d}-u{s['update']:08d}",
                                     self.oracle.policy(update=s["update"]))
            level["snapshot"] = snapshot
            reason = self.assess(level, snapshot) if assess else None
            if reason is not None:
                self.admit(level, reason)
                admitted = True
        if rotate and not admitted:
            s.update(cursor=(cursor + 1) % len(s["levels"]), slice_updates=0, target=None)
        if elapsed is not None:
            s["elapsed"] = elapsed()
        metric = dict(metric, update=s["update"], elapsed=s["elapsed"], level=cursor,
                      population=len(s["population"]), nash_gap=s["nash"]["duality_gap"],
                      prd_exploit=s["prd"]["max_exploit"])
        s["last_metric"] = metric
        self.commit()
        self.prune_training_states()
        return metric

    def deployment(self):
        first = self.state["levels"][0]
        payload = load(self.output / first["checkpoint"])
        policy = payload["policy"].copy()
        policy["update"] = self.state["update"]
        return policy
