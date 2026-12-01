"""Typed, normalized configuration shared by the launcher and checkpoints."""

from dataclasses import asdict, dataclass, fields
import math
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from . import ROOT


@dataclass(frozen=True)
class Environment:
    game: str = "lol"
    champions: tuple[str, ...] = ("aatrox",)
    deck: str = "xbow"
    pool: str = "full112"
    limit: float | None = None
    games: int = 32
    threads: int = 4


@dataclass(frozen=True)
class Network:
    width: int = 256
    layers: int = 2
    entity_dim: int = 128
    heads: int = 8
    privileged_critic: bool = True
    auxiliary: bool = True


@dataclass(frozen=True)
class SelfPlay:
    surrogate: str = "ppo"
    ppo_epsilon: float = 0.2
    ripo_delta: float = 0.01
    ripo_epsilon_max: float = 2.0
    beta_neurd: float = 2.0
    neurd_ratio_cap: float = 2.0
    magnet_mode: str = "none"
    magnet_alpha: float = 0.0
    magnet_head_scales: tuple[float, ...] = ()
    magnet_warmup: int = 0
    magnet_tau: float = 0.01
    magnet_ema_interval: str = "step"
    magnet_lag: int = 20
    mix_fractions: tuple[float, ...] = (0.50, 0.75, 0.90)
    magnet_schedule: str = "constant"
    magnet_decay_updates: int = 1000
    magnet_damping: float = 0.0
    rnad_mode: str = "kl"
    rnad_alpha: float = 1.0
    stage_updates: int = 100
    exploration: str = "none"
    exploration_alpha: float = 0.0
    entropy_targets: tuple[float, ...] = ()
    prior_mode: str = "none"
    league_mode: str = "selfplay"
    historical_ratio: float = 0.25
    snapshot_every: int = 10
    active_opponents: int = 4
    strata: str = "log"
    pfsp_power: float = 2.0
    pfsp_epsilon: float = 0.01
    generation_updates: int = 100
    admission_threshold: float = 0.55
    pipeline_levels: int = 2
    pipeline_refresh_updates: int = 20
    pipeline_eval_pairs: int = 16
    prd_exploration_gamma: float = 0.4
    oracle_init: str = "prd_sample"
    oracle_min_updates: int = 50
    oracle_max_updates: int = 200
    oracle_win_threshold: float = 0.72
    oracle_patience: int = 3
    oracle_stability_tolerance: float = 0.02


@dataclass(frozen=True)
class Train:
    lr: float = 0.00006
    lr_schedule: str = "constant"
    lr_decay_updates: int = 1000
    lr_floor: float = 0.1
    lr_hold_updates: int = 0
    kl_target: float = 0.0
    grad_clip: float = 1.0
    weight_decay: float = 0.01
    value_weight: float = 0.5
    auxiliary_weight: float = 0.0
    lambda_v: float = 0.995
    lambda_a: float = 0.99
    shape_weight: float = 0.0
    shape_gamma: float = 0.998
    rollout_steps: int = 128
    bptt: int = 32
    epochs: int = 1
    minibatch: int = 256
    bf16: bool = True
    cuda_graph: bool = False
    policy_ema: float = 0.99


@dataclass(frozen=True)
class Run:
    device: str = "cuda"
    seed: int = 7301
    updates: int | None = None
    max_hours: float | None = None
    snapshot_every: int = 10
    eval_every: int = 0
    eval_pairs: int = 8
    auto_plot: bool = False


PARTS = {"environment": Environment, "network": Network, "selfplay": SelfPlay,
         "train": Train, "run": Run}
FILES = dict(zip(PARTS, ("env.cfg", "net.cfg", "selfplay.cfg", "train.cfg", "run.cfg")))
SCHEDULES = {"constant", "cosine", "power_law", "piecewise_hold_cosine"}
SURROGATES = {"ppo", "ripo", "ripo_factored", "neurd"}
MAGNETS = {"none", "uniform", "emagnet_rev", "emagnet_fwd", "window_rev",
           "window_fwd", "mix_rev", "rnad"}
LEAGUES = {"selfplay", "uniform_fsp", "stratified_pfsp", "league", "p2sro"}
CHAMPIONS = tuple(sorted(path.stem for path in (ROOT / "spec" / "champions").glob("*.json")))


@dataclass(frozen=True)
class Config:
    environment: Environment
    network: Network
    selfplay: SelfPlay
    train: Train
    run: Run

    @property
    def game(self) -> str:
        return self.environment.game

    def serializable(self) -> dict:
        def section(part):
            return {key: list(value) if isinstance(value, tuple) else value
                    for key, value in asdict(part).items()}
        return {name: section(getattr(self, name)) for name in PARTS}

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        if set(data) != PARTS.keys():
            raise ValueError("Expected environment, network, selfplay, train and run sections")
        def value(kind, item, field):
            origin = get_origin(kind)
            if origin is UnionType:
                return None if item is None else value(get_args(kind)[0], item, field)
            if origin is tuple and isinstance(item, (list, tuple)):
                return tuple(value(get_args(kind)[0], entry, field) for entry in item)
            if type(item) is kind or kind is float and type(item) is int:
                return item
            raise ValueError(f"Invalid type for {field}")

        parts = {}
        for name, part in PARTS.items():
            schema = get_type_hints(part)
            if not isinstance(data[name], dict) or set(data[name]) != schema.keys():
                raise ValueError(f"Invalid fields in {name}")
            parts[name] = part(**{key: value(kind, data[name][key], f"{name}.{key}")
                                 for key, kind in schema.items()})
        return cls(**parts).validate()

    def signature(self) -> dict:
        environment = self.serializable()["environment"]
        keys = ("game", "champions") if self.game == "lol" else ("game", "deck", "pool")
        return {
            "environment": {key: environment[key] for key in keys},
            "network": self.serializable()["network"],
            "prior_mode": self.selfplay.prior_mode,
        }

    def entropy_minima(self) -> tuple[float, ...]:
        return self.selfplay.entropy_targets or ((.22, .45, .15) if self.game == "lol" else (.22, 1.0))

    def validate(self) -> "Config":
        e, n, s, t, r = self.environment, self.network, self.selfplay, self.train, self.run

        def require(condition, message):
            if not condition:
                raise ValueError(message)

        for part in (e, n, s, t, r):
            for raw in fields(part):
                value = getattr(part, raw.name)
                values = value if isinstance(value, tuple) else (value,)
                require(all(not isinstance(v, float) or math.isfinite(v) for v in values),
                        f"{raw.name} must be finite")
        require(e.game in {"lol", "cr"}, "environment.game must be lol or cr")
        if e.game == "lol":
            require(e.champions and set(e.champions) <= set(CHAMPIONS)
                    and len(set(e.champions)) == len(e.champions), "Invalid LoL champion roster")
            require(n.layers <= 3, "LoL uses one to three recurrent layers")
            require(e.threads <= 256 and e.games <= 65536, "LoL batch exceeds native limits")
            require(n.entity_dim >= 16 and n.entity_dim % 4 == 0, "LoL entity_dim must be a multiple of 4")
            require(e.limit is None or e.limit > 0, "LoL limit must be positive")
            require(not t.cuda_graph, "cuda_graph is available for stateless CR inference")
            require(t.shape_weight == 0, "Dense shaping is available for CR BattleNet")
        else:
            from .games.cr.catalog import CLASSIC_DECKS
            require(e.deck in {"classic6", "random"} or e.deck in CLASSIC_DECKS
                    and len(set(CLASSIC_DECKS[e.deck])) == 8, "Invalid CR deck")
            require(e.pool == "full112" or e.deck == "random" and e.pool == "classic32",
                    "CR pool can select classic32 for random decks or use full112")
            require(e.limit is None, "CR uses the engine's match duration")
            require(n.heads >= 1 and n.width % n.heads == 0, "CR width must be divisible by heads")
            require(not n.privileged_critic, "CR BattleNet uses a public critic")
        require(min(e.games, e.threads, n.width, n.layers) >= 1, "Invalid environment or network size")
        require(s.surrogate in SURROGATES and s.magnet_mode in MAGNETS and s.league_mode in LEAGUES,
                "Unknown surrogate, magnet_mode or league_mode")
        require(s.prior_mode in {"none", "game_default"} and
                s.exploration in {"none", "entropy_floor", "entropy_barrier"}, "Invalid exploration or prior")
        require(s.rnad_mode in {"kl", "reward_transform"} and s.magnet_ema_interval in {"step", "update"},
                "Invalid R-NaD or EMA interval")
        require(s.magnet_schedule in SCHEDULES and t.lr_schedule in SCHEDULES, "Unknown schedule")
        require(s.strata in {"log", "uniform"}, "Unknown PFSP strata")
        require(s.oracle_init in {"prd_sample", "best", "latest", "scratch"}, "Unknown oracle_init")
        require(0 < s.ppo_epsilon <= 1 and min(s.ripo_delta, s.ripo_epsilon_max, s.beta_neurd) > 0
                and s.neurd_ratio_cap >= 1, "Invalid surrogate clipping settings")
        require(0 < s.magnet_tau <= 1 and 0 < s.rnad_alpha <= 1 and s.magnet_warmup >= 0,
                "Invalid magnet blending or warmup")
        require(s.mix_fractions and all(0 < f < 1 for f in s.mix_fractions)
                and len(set(s.mix_fractions)) == len(s.mix_fractions), "Expected distinct mix_fractions in (0, 1)")
        require(min(s.magnet_alpha, s.magnet_damping, s.exploration_alpha,
                    *s.magnet_head_scales, *s.entropy_targets) >= 0, "Negative regularization setting")
        require(all(len(values) <= (3 if self.game == "lol" else 2)
                    for values in (s.magnet_head_scales, s.entropy_targets)), "Too many action head settings")
        require(s.exploration != "entropy_barrier" or len(self.entropy_minima()) == (3 if self.game == "lol" else 2),
                "Entropy barrier requires one target per action head")
        require(s.magnet_mode != "mix_rev" or len(set(s.magnet_head_scales)) <= 1,
                "Joint mixture KL uses a single coefficient")
        require(s.magnet_mode != "rnad" or s.rnad_mode != "reward_transform" or not s.magnet_head_scales,
                "R-NaD reward transform uses a single coefficient")
        require(min(s.magnet_lag, s.stage_updates, s.magnet_decay_updates, s.snapshot_every, s.active_opponents,
                    s.generation_updates, s.pipeline_levels, s.pipeline_refresh_updates, s.pipeline_eval_pairs,
                    s.oracle_min_updates, s.oracle_patience) >= 1, "Expected positive self-play intervals and sizes")
        require(s.oracle_max_updates >= s.oracle_min_updates and 0 <= s.prd_exploration_gamma <= 1
                and 0.5 <= s.oracle_win_threshold <= 1 and 0 <= s.oracle_stability_tolerance <= 1,
                "Invalid oracle stopping settings")
        require(s.pfsp_power > 0 and s.pfsp_epsilon > 0 and 0.5 <= s.admission_threshold <= 1
                and 0 <= s.historical_ratio <= 1, "Invalid opponent sampling or admission settings")
        require(min(t.lr, t.grad_clip, t.minibatch, t.epochs, t.bptt, t.rollout_steps, t.lr_decay_updates) > 0
                and min(t.value_weight, t.auxiliary_weight, t.shape_weight, t.weight_decay, t.kl_target,
                        t.lr_hold_updates) >= 0, "Invalid training sizes, rates or weights")
        require(all(0 <= x <= 1 for x in (t.lr_floor, t.lambda_v, t.lambda_a, t.shape_gamma, t.policy_ema)),
                "Expected training fractions in [0, 1]")
        require(t.auxiliary_weight == 0 or n.auxiliary, "auxiliary_weight requires network.auxiliary")
        require(r.seed >= 0 and r.snapshot_every > 0 and r.eval_pairs > 0 and r.eval_every >= 0,
                "Invalid seed or publication intervals")
        validate_budget(r.updates, r.max_hours)
        require(r.device == "cpu" or r.device == "cuda" or
                (r.device.startswith("cuda:") and r.device[5:].isdecimal()), "Invalid run.device")
        return self


def validate_budget(updates: int | None, max_hours: float | None) -> None:
    if updates is not None and updates < 0:
        raise ValueError("updates must be nonnegative")
    if max_hours is not None and (not math.isfinite(max_hours * 3600) or max_hours <= 0):
        raise ValueError("max_hours must be finite and positive")
