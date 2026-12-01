"""Full-history opponent sampling and generational exploiter admission."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..config import SelfPlay
from ..provenance import load, save


@dataclass(frozen=True)
class Opponent:
    file: Path
    weight: float


class OpponentPool:
    """All published members stay on disk; only the selected roster is resident."""

    def __init__(self, settings: SelfPlay, folder: Path):
        self.config, self.folder = settings, folder
        self.history: list[str] = []
        self.rates: dict[str, list[float]] = {}

    def publish(self, update: int, policy: dict) -> None:
        key = f"{update:08d}-{uuid4().hex}.pt"
        save(self.folder / key, policy)
        self.history.append(key)
        self.rates[key] = [0.0, 0]

    def active(self, rng: np.random.Generator) -> tuple[Opponent, ...]:
        if not self.history or self.config.league_mode == "selfplay":
            return ()
        n = len(self.history)
        if self.config.league_mode == "uniform_fsp":
            # Uniform marginal over the full archive, with bounded residency.
            keys = [self.history[i] for i in rng.choice(n, min(n, self.config.active_opponents), replace=False)]
            weights = np.full(len(keys), 1 / len(keys))
        else:
            split = min(n, self.config.active_opponents)
            if self.config.strata == "uniform":
                bins = np.array_split(np.arange(n), split)
            else:
                # Reserve one index per stratum, allocating the remaining
                # population geometrically so the earliest members remain represented.
                ends = np.r_[0, np.floor(np.expm1(np.linspace(0, np.log1p(n - split), split + 1))[1:]
                                         + 1e-9).astype(int) + np.arange(1, split + 1)]
                ends[-1] = n
                bins = [np.arange(lo, hi) for lo, hi in zip(ends, ends[1:])]
            keys = [self.history[rng.choice(stratum)] for stratum in bins]
            priority = np.array([(1 - self.win_rate(key)) ** self.config.pfsp_power
                                 + self.config.pfsp_epsilon for key in keys])
            weights = priority / priority.sum()
        return tuple(Opponent(self.folder / key, float(weight)) for key, weight in zip(keys, weights))

    def win_rate(self, key: str) -> float:
        wins, games = self.rates[key]
        return (wins + 1) / (games + 2)

    def record(self, key: str, score: float) -> None:
        self.rates[key][0] += score
        self.rates[key][1] += 1

    def state_dict(self) -> dict:
        return dict(history=list(self.history), rates={key: list(value) for key, value in self.rates.items()})

    def restore(self, state: dict) -> None:
        self.history, self.rates = list(state["history"]), dict(state["rates"])
        if any(not (self.folder / file).is_file() for file in self.history):
            raise RuntimeError(f"Missing league history under {self.folder}")


class GenerationalLeague:
    """Round-robin training slices for Main, Main-Exploiter and League-Exploiter."""

    def __init__(self, trainer, folder: Path, pairs: int):
        self.trainer, self.folder, self.pairs = trainer, folder, pairs
        self.config = trainer.config.selfplay
        self.state = None
        self.resident = None

    def artifact(self, role, name, payload):
        file = f"{role}/{name}-{uuid4().hex}.pt"
        save(self.folder / file, payload)
        return file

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
                if phase == "main-exploiter":
                    s["phase"] = "league-exploiter"
                else:
                    s["phase"] = "main"
                    s["generation"] += 1
            s["local"] = 0
        return dict(metrics, update=s["update"], phase=phase, generation=s["generation"])
