"""Full-history opponent sampling and generational exploiter admission."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

import numpy as np

from ..config import SelfPlay
from ..provenance import load, read_json, save, write_text


@dataclass(frozen=True)
class Opponent:
    file: Path
    weight: float


class PFSPRecord(TypedDict):
    ema: float
    games: int


def record_score(rates: dict[str, PFSPRecord], key: str, score: float, alpha: float) -> None:
    if not 0 <= score <= 1:
        raise ValueError(f"Invalid PFSP score {score} for {key}")
    observed = rates.setdefault(key, {"ema": 0.5, "games": 0})
    observed["ema"] += alpha * (score - observed["ema"])
    observed["games"] += 1


def win_rate(rates, key):
    observed = rates.get(Path(key).name)
    return observed["ema"] if observed is not None else 0.5


def pool_summary(history, rates):
    scores = [win_rate(rates, key) for key in history if Path(key).name in rates]
    return dict(pfsp_mean=sum(scores) / len(scores), pfsp_min=min(scores)) if scores else {}


def pfsp_distribution(config, folder, keys, rates):
    if not keys:
        return ()
    priority = np.array([(1 - win_rate(rates, key)) ** config.pfsp_power
                         + config.pfsp_epsilon for key in keys])
    priority /= priority.max()
    weights = priority / priority.sum()
    return tuple(Opponent(folder / key, float(w)) for key, w in zip(keys, weights))


def resident_roster(opponents, limit, rng):
    if len(opponents) <= limit:
        return opponents
    # E[N_i / limit] = p_i for the multiplicity N_i of each frozen identity.
    draws = rng.choice(len(opponents), size=limit, p=[opp.weight for opp in opponents])
    ids, counts = np.unique(draws, return_counts=True)
    return tuple(Opponent(opponents[i].file, float(n / limit)) for i, n in zip(ids, counts))


class OpponentPool:
    """All published members stay on disk; only the selected roster is resident."""

    def __init__(self, settings: SelfPlay, folder: Path):
        self.config, self.folder = settings, folder
        self.history: list[str] = []
        self.rates: dict[str, PFSPRecord] = {}

    def publish(self, update: int, policy: dict) -> None:
        key = f"{update:08d}-{uuid4().hex}.pt"
        save(self.folder / key, policy)
        self.history.append(key)

    def distribution(self) -> tuple[Opponent, ...]:
        mode = self.config.league_mode
        if not self.history or mode == "selfplay":
            return ()
        if mode == "uniform_fsp":
            return tuple(Opponent(self.folder / key, 1 / len(self.history)) for key in self.history)
        return pfsp_distribution(self.config, self.folder, self.history, self.rates)

    def win_rate(self, key: str) -> float:
        return win_rate(self.rates, key)

    def record(self, key: str, score: float) -> None:
        record_score(self.rates, key, score, self.config.pfsp_ema_alpha)

    def weighted_score(self, distribution: tuple[Opponent, ...]) -> float:
        return sum(opp.weight * self.win_rate(opp.file.name) for opp in distribution)

    def historical_ratio(self, weighted_score: float | None = None) -> float:
        if not self.history:
            return 0.0
        cfg = self.config
        if not cfg.pfsp_adaptive:
            return cfg.historical_ratio
        games = sum(self.rates[key]["games"] for key in self.history if key in self.rates)
        # Shrink the full-pool estimate toward the target with 64 prior games.
        score = self.weighted_score(self.distribution()) if weighted_score is None else weighted_score
        deficit = (cfg.pfsp_target_score - score) * (games / (games + 64))
        return min(cfg.historical_ratio_max, max(cfg.historical_ratio_min,
                                               cfg.historical_ratio + cfg.pfsp_adaptive_gain * deficit))

    def forget_unplayed(self, played: set[str]) -> None:
        decay = self.config.pfsp_forget_rate
        if decay:
            for key in self.history:
                if key in self.rates and key not in played:
                    observed = self.rates[key]
                    observed["ema"] = 0.5 + (1 - decay) * (observed["ema"] - 0.5)

    def summary(self) -> dict:
        return pool_summary(self.history, self.rates)

    def state_dict(self) -> dict:
        return dict(history=list(self.history), rates={key: dict(value) for key, value in self.rates.items()})

    def restore(self, state: dict) -> None:
        self.history = list(state["history"])
        self.rates = {key: dict(value) for key, value in state["rates"].items()}
        if any(not (self.folder / file).is_file() for file in self.history):
            raise RuntimeError(f"Missing league history under {self.folder}")


class League:
    """Publish immutable learner and opponent files before replacing the run journal."""

    def __init__(self, trainer, folder: Path, pairs: int):
        self.trainer, self.folder, self.pairs = trainer, folder, pairs
        self.config = trainer.config.selfplay
        self.state = None
        self.resident = None
        self.created = set()

    def artifact(self, role, name, payload):
        file = f"{role}/{name}-{uuid4().hex}.pt"
        save(self.folder / file, payload)
        self.created.add(file)
        return file

    def cleanup(self, before):
        for file in (before | self.created) - self.files():
            (self.folder / file).unlink(missing_ok=True)
        self.created.clear()


class GenerationalLeague(League):
    """Round-robin training slices for Main, Main-Exploiter and League-Exploiter."""

    def files(self):
        s = self.state
        return set((*s["main"], *s["exploiters"], *s["active"].values()))

    def initialize(self, weights):
        self.trainer.reset("league/main", self.trainer.config.run.seed, weights)
        main = self.artifact("main", "g0000", self.trainer.policy())
        active = {"main": self.artifact("active", "main", self.trainer.state())}
        self.state = dict(update=0, generation=0, phase="main", local=0, main=[main], exploiters=[], active=active,
                          admissions=[])
        self.resident = "main"

    def restore(self, payload):
        self.state = payload
        self.resident = None
        for file in (*payload["main"], *payload["exploiters"], *payload["active"].values()):
            if not (self.folder / file).is_file():
                raise RuntimeError(f"Missing league artifact {file}")

        size = self.config.generation_updates
        completed, local = divmod(payload["update"], size)
        generation, index = divmod(completed, 3)
        phase = ("main", "main-exploiter", "league-exploiter")[index]
        expected = {"main": (generation + bool(index)) * size + (local if not index else 0)}
        if index and local:
            expected[phase] = local
        if ((generation, phase, local) != (payload["generation"], payload["phase"], payload["local"])
                or expected.keys() != payload["active"].keys()):
            raise ValueError("Inconsistent league update or phase")
        for role, count in expected.items():
            scope = "league/main" if role == "main" else f"league/{role}-g{generation:04d}"
            self.trainer.validate_state(load(self.folder / payload["active"][role]),
                                        expected_update=count, expected_scope=scope)

    def estimate(self, candidate, targets):
        return float(np.mean([self.trainer.play(candidate, self.folder / file, self.pairs, 0x1EA6 + self.state["generation"]).score
                              for file in targets]))

    def step(self):
        s = self.state
        phase = s["phase"]
        if self.resident != phase:
            if phase in s["active"]:
                self.trainer.restore(load(self.folder / s["active"][phase]))
            else:
                parent = self.folder / s["main"][-1] if phase == "main-exploiter" else None
                seed = self.trainer.config.run.seed + 2 * s["generation"] + (1 if parent else 2)
                self.trainer.reset(f"league/{phase}-g{s['generation']:04d}", seed, parent)
            self.resident = phase
        if phase == "main-exploiter":
            opponents = s["main"][-1:]
        else:
            opponents = s["main"] + s["exploiters"]
        roster = tuple(Opponent(self.folder / file, 1 / len(opponents)) for file in opponents)
        metrics = self.trainer.train(roster)
        s["local"] += 1
        s["update"] += 1
        s["active"][phase] = self.artifact("active", f"{phase}-{s['update']:08d}", self.trainer.state())
        if s["local"] >= self.config.generation_updates:
            policy = self.trainer.policy(update=s["update"])
            if phase == "main":
                s["main"].append(self.artifact("main", f"g{s['generation'] + 1:04d}", policy))
                s["phase"] = "main-exploiter"
            else:
                score = self.estimate(policy, opponents)
                admission = {"role": phase, "generation": s["generation"], "score": score, "update": s["update"]}
                if score >= self.config.admission_threshold:
                    file = self.artifact("exploiters", phase, policy)
                    admission["file"] = file
                    s["exploiters"].append(file)
                s["admissions"].append(admission)
                del s["active"][phase]
                self.trainer.retire_scope(self.trainer.scope)
                if phase == "main-exploiter":
                    s["phase"] = "league-exploiter"
                else:
                    s["phase"] = "main"
                    s["generation"] += 1
            s["local"] = 0
        return dict(metrics, update=s["update"], phase=phase, generation=s["generation"])


@dataclass(frozen=True)
class MainMixture:
    """Two disjoint frozen opponent distributions. Label zero denotes live self-play."""

    pfsp: tuple[Opponent, ...]
    exploiters: tuple[Opponent, ...]
    ratios: tuple[float, float, float]

    def resident(self, limit, rng):
        slots = limit
        if self.pfsp and self.exploiters:
            share = self.ratios[1] / (self.ratios[1] + self.ratios[2])
            slots = min(limit - 1, max(1, limit - len(self.exploiters), round(limit * share)))
        pfsp = resident_roster(self.pfsp, slots, rng)
        exploiters = resident_roster(self.exploiters, limit - len(pfsp), rng)
        return MainMixture(pfsp, exploiters, self.ratios)

    def draw(self, games, rng):
        # Random-offset systematic rounding gives exact integral quotas, with
        # unbiased floor/ceil counts even for a one-game batch.
        positions = np.minimum((np.arange(games) + rng.random()) / games, np.nextafter(1., 0.))
        edges = np.cumsum(self.ratios)
        groups = np.searchsorted(edges / edges[-1], positions, side="right")
        rng.shuffle(groups)
        labels = np.zeros(games, dtype=np.int64)
        for category, (pool, offset) in enumerate(((self.pfsp, 1), (self.exploiters, 1 + len(self.pfsp))), 1):
            selected = groups == category
            if selected.any():
                labels[selected] = offset + rng.choice(len(pool), selected.sum(), p=[o.weight for o in pool])
        return labels, np.bincount(groups, minlength=3)


class MixedLeague(League):
    """Interleave one update per role, keeping only one trainable network resident."""

    roles = ("main", "main-exploiter", "league-exploiter")

    def __init__(self, trainer, folder, pairs):
        super().__init__(trainer, folder, pairs)
        self.magnet_paths = {}

    def track_magnets(self, role, learner):
        self.magnet_paths[role] = [f"magnets/{learner['scope']}/{name}"
                                   for name in learner["magnet"]["history"].values()]
        self.created.update(self.magnet_paths[role])

    def save_player(self, role):
        step = self.state["update"]
        learner = self.trainer.state()
        self.track_magnets(role, learner)
        self.state["active"][role] = self.artifact("active", role, learner)
        policy = self.artifact(role, f"u{step:08d}", dict(learner["policy"], update=step))
        self.state["players"][role] = policy
        return policy

    def reset_exploiters(self):
        s = self.state
        s["target"] = s["players"]["main"]
        for i, role in enumerate(self.roles[1:], 1):
            seed = self.trainer.config.run.seed + 2 * s["generation"] + i
            parent = self.folder / s["target"] if i == 1 else None
            self.trainer.reset(f"league/{role}-g{s['generation']}", seed, parent)
            self.save_player(role)
        self.resident = self.roles[-1]
        s["rates"]["league-exploiter"] = {}

    def initialize(self, weights):
        self.state = dict(update=0, generation=0, phase="main", active={}, players={}, archive=[],
                          rates={"main": {}}, admissions=[])
        self.trainer.reset("league/main", self.trainer.config.run.seed, weights)
        self.state["archive"].append(self.save_player("main"))
        self.reset_exploiters()

    def files(self):
        s = self.state
        paths = set((*s["active"].values(), *s["players"].values(), *s["archive"], s["target"]))
        return paths.union(*self.magnet_paths.values())

    def restore(self, payload):
        self.state, self.resident = payload, None
        rounds, index = divmod(payload["update"], len(self.roles))
        generation = rounds // self.config.generation_updates
        if (payload["phase"] != self.roles[index] or generation != payload["generation"]
                or set(payload["active"]) != set(self.roles)):
            raise ValueError("Inconsistent mixed league update or phase")
        for i, role in enumerate(self.roles):
            learner = load(self.folder / payload["active"][role])
            count = rounds + int(i < index)
            if i:
                count -= generation * self.config.generation_updates
            scope = f"league/{role}-g{generation}" if i else "league/main"
            self.trainer.validate_state(learner, expected_update=count, expected_scope=scope)
            self.track_magnets(role, learner)
        referenced = self.files()
        for file in referenced:
            if not (self.folder / file).is_file():
                raise RuntimeError(f"Missing mixed league artifact {file}")
        self.reconcile_files()

    def reconcile_files(self):
        # A crash can leave new immutable files on either side of the commit.
        # Only the atomically published journal owns snapshots.
        keep = {self.folder / file for file in self.files()}
        for directory in (*self.roles, "active", "magnets/league"):
            for path in (self.folder / directory).rglob("*.pt"):
                if path not in keep:
                    path.unlink()
            for partial in (self.folder / directory).rglob(".*.pt.*.tmp"):
                partial.unlink()
        for partial in (self.folder / "checkpoints").glob(".update-*.pt.*.tmp"):
            partial.unlink()
        for partial in self.folder.glob(".latest.pt.*.tmp"):
            partial.unlink()

    def opponents(self, role):
        cfg, s = self.config, self.state
        if role == "main-exploiter":
            return (Opponent(self.folder / s["target"], 1.0),)
        if role == "league-exploiter":
            return pfsp_distribution(cfg, self.folder, s["archive"], s["rates"][role])
        history = [path for path in s["archive"] if path.startswith("main/")]
        exploiters = list(dict.fromkeys([path for path in s["archive"] if not path.startswith("main/")]
                                         + [s["players"][r] for r in self.roles[1:]]))
        pfsp, active = (), ()
        if cfg.pfsp_ratio:
            pfsp = pfsp_distribution(cfg, self.folder, history, s["rates"][role])
        if cfg.exploiter_ratio:
            active = tuple(Opponent(self.folder / path, 1 / len(exploiters)) for path in exploiters)
        return MainMixture(pfsp, active, (cfg.selfplay_ratio, cfg.pfsp_ratio, cfg.exploiter_ratio))

    def benchmarks(self):
        archive = self.state["archive"]
        initial = archive[0]
        targets = {"Initial Main": initial}
        current = self.state["players"]["main"]
        previous = next((p for p in reversed(archive) if p.startswith("main/") and p != current), initial)
        if previous != initial:
            targets["Previous archived Main"] = previous
        return targets

    def prune(self):
        limit = self.trainer.config.run.max_snapshots
        if limit is None:
            return
        s = self.state
        # Pin the initial benchmark. files() also protects active learners and the generation target.
        archive = s["archive"]
        if len(archive) > limit:
            expired = archive[1:1 + len(archive) - limit]
            del archive[1:1 + len(expired)]
            for rates in s["rates"].values():
                for path in expired:
                    rates.pop(Path(path).name, None)
        del s["admissions"][:-limit]

    def assess(self, role, file, opponents):
        s = self.state
        seed = 0x1EA6 + s["generation"]
        opponents = resident_roster(opponents, self.config.active_opponents, np.random.default_rng(seed))
        matches = []
        for opponent in opponents:
            result = self.trainer.play(self.folder / file, opponent.file, self.pairs, seed)
            matches.append(dict(opponent=str(opponent.file.relative_to(self.folder)), weight=opponent.weight,
                                wins=result.wins, draws=result.draws, losses=result.losses, score=result.score))
        score = math.fsum(m["weight"] * m["score"] for m in matches) / math.fsum(m["weight"] for m in matches)
        admission = dict(role=role, generation=s["generation"], update=s["update"], score=score,
                         admitted=score >= self.config.admission_threshold, pairs=self.pairs * len(matches),
                         seed=seed, matches=matches)
        if admission["admitted"]:
            s["archive"].append(file)
            admission["file"] = file
        s["admissions"].append(admission)
        return admission

    def step(self):
        s = self.state
        role = s["phase"]
        if self.resident != role:
            self.trainer.restore(load(self.folder / s["active"][role]))
            self.resident = role
        opponents = self.opponents(role)

        tracked = {Path(path).name for path in s["archive"] if role != "main" or path.startswith("main/")}
        points, games = 0.0, 0

        def record(key, score):
            nonlocal points, games
            if key not in tracked:
                return
            if role == "main":
                points += score
                games += 1
            record_score(s["rates"][role], key, score, self.config.pfsp_ema_alpha)

        metrics = self.trainer.train(opponents,
                                     record=None if role == "main-exploiter" else record)
        s["update"] += 1
        file = self.save_player(role)
        last = self.trainer.update % self.config.generation_updates == 0
        generation = s["generation"]
        if role == "main":
            if games:
                metrics.update(pfsp_score=points / games, pfsp_completed=games)
            metrics.update(pool_summary(s["archive"], s["rates"]["main"]))
            s["main_diagnostics"] = {k: metrics[k] for k in ("policy_entropy", "emagnet_kl") if k in metrics}
            s["main_diagnostics"]["update"] = s["update"]
            if last or self.trainer.update % self.config.snapshot_every == 0:
                s["archive"].append(file)
        elif last:
            metrics["admission"] = self.assess(role, file, opponents)
        index = self.roles.index(role)
        s["phase"] = self.roles[(index + 1) % len(self.roles)]
        if last and role == "league-exploiter":
            for retired in self.roles[1:]:
                self.trainer.retire_scope(f"league/{retired}-g{s['generation']}")
            s["generation"] += 1
            self.reset_exploiters()
        self.prune()
        return dict(metrics, update=s["update"], phase=role, generation=generation)

    def progress(self, evaluation=None):
        s = self.state
        main = s.get("main_diagnostics", {})
        reports = read_json(evaluation) if evaluation else {}

        def scores(history):
            items = [f"{name} {r['score']:.1%} ({r['wins']}/{r['draws']}/{r['losses']})"
                     for name, r in reports.items() if ("checkpoint" in r) == history]
            return (", ".join(items) + f" at u{int(evaluation.stem.split('-')[1])}") if items else "pending"

        def measurement(key):
            return f"{main[key]:.5g} at u{main['update']}" if key in main else "pending"

        rates = s["rates"]["main"]
        observed = [Path(p).name for p in s["archive"] if p.startswith("main/") and Path(p).name in rates]
        games = sum(rates[key]["games"] for key in observed)
        pool = f"{pool_summary(observed, rates)['pfsp_mean']:.1%} EMA ({games} games)" if observed else "no finished games"
        latest = {a["role"]: a for a in s["admissions"]}
        admissions = ", ".join(f"{role} {a['score']:.1%} ({'in' if a['admitted'] else 'out'}, u{a['update']})"
                               for role, a in latest.items()) or "pending"
        lines = ["# Mixed league", "", f"Committed update {s['update']} · generation {s['generation']} · "
                 f"next learner {s['phase']}", "", "| Diagnostic | Latest measurement |", "| --- | --- |",
                 f"| Main vs fixed bots (W/D/L) | {scores(False)} |",
                 f"| Main vs history | Paired {scores(True)} (W/D/L). Retained PFSP score {pool} |",
                 f"| Main policy entropy (nats) | {measurement('policy_entropy')} |",
                 f"| Main KL(policy ∥ EMAgnet), nats | {measurement('emagnet_kl')} |",
                 f"| Exploiter admission (threshold {self.config.admission_threshold:.0%}) | {admissions} |",
                 "", "| Update | Candidate | Paired score | Admitted |",
                 "| ---: | --- | ---: | --- |"]
        for a in s["admissions"]:
            lines.append(f"| {a['update']} | {a['role']} | {a['score']:.4f} | {'yes' if a['admitted'] else 'no'} |")
        if observed:
            lines.extend(["", "| PFSP Main checkpoint | Main score (EMA) | Finished games |", "| --- | ---: | ---: |"])
            lines.extend(f"| {key.split('-')[0]} | {win_rate(rates, key):.1%} | {rates[key]['games']} |"
                         for key in observed)
        write_text(self.folder / "PROGRESS.md", "\n".join(lines) + "\n")
