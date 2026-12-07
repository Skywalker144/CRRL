"""Typed, normalized configuration shared by the launcher and checkpoints."""

from dataclasses import asdict, dataclass, field, fields
import math
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from . import ROOT
from .games import GAMES


@dataclass(frozen=True)
class Environment:
    game: str = "lol"
    champions: tuple[str, ...] = ("aatrox",)
    deck: str = "xbow"
    pool: str = "full112"
    limit: float | None = None
    games: int = 32
    threads: int = 4
    enable_bushes: bool = False
    start_level: int = 1
    enable_shop: bool = True
    timeout_value: float = field(default=-1.0, kw_only=True)
    kill_time_bonus: float = field(default=0.0, kw_only=True)


@dataclass(frozen=True)
class Network:
    width: int = 256
    layers: int = 2
    entity_dim: int = 128
    heads: int = 8
    privileged_critic: bool = True
    auxiliary: bool = True
    arch: str = field(default="battlenet", kw_only=True)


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
    magnet_tau: float = 0.005
    magnet_ema_interval: str = "update"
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
    pfsp_ema_alpha: float = 0.04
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
    search_mode: str = "none"
    search_candidates: int = 12
    search_full_sims: int = 32
    search_cheap_sims: int = 0
    cheap_search_prob: float = 0.85
    search_policy_weight: float = 1.0
    search_temperature: float = 1.2
    selfplay_ratio: float = field(default=0.40, kw_only=True)
    pfsp_ratio: float = field(default=0.35, kw_only=True)
    exploiter_ratio: float = field(default=0.25, kw_only=True)
    cf_regret_weight: float = field(default=0.0, kw_only=True)
    prior_decay_updates: int = field(default=0, kw_only=True)
    slot_kl_tail: float = 0.0
    magnet_warmup_uniform: bool = field(default=False, kw_only=True)


# Preserve the original mixed-league block's checkpoint representation.
OPTIONAL_SELFPLAY = {name: getattr(SelfPlay, name)
                     for name in ("selfplay_ratio", "pfsp_ratio", "exploiter_ratio", "cf_regret_weight")}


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
    compact_learner_entities: bool = field(default=False, kw_only=True)
    policy_ema: float = 0.98
    policy_ema_interval: str = "update"
    behavior_temperature: float = 1.0
    vtrace_rho_bar: float = 1.0
    vtrace_c_bar: float = 1.0
    use_vtrace: bool = False
    kl_target_low: float = field(default=0.0, kw_only=True)
    kl_target_high: float = field(default=0.0, kw_only=True)
    kl_lr_up: float = field(default=1.03, kw_only=True)
    kl_lr_down: float = field(default=0.95, kw_only=True)
    lr_scale_min: float = field(default=0.15, kw_only=True)
    lr_scale_max: float = field(default=1.2, kw_only=True)
    anchor_beta: float = field(default=0.0, kw_only=True)
    kl_limit: float = field(default=0.0, kw_only=True)
    shape_hold_updates: int = field(default=0, kw_only=True)
    shape_decay_updates: int = field(default=0, kw_only=True)
    ema_warmup: bool = True
    event_lambdas: tuple[float, ...] = field(default=(), kw_only=True)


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
    max_snapshots: int | None = None


PARTS = {"environment": Environment, "network": Network, "selfplay": SelfPlay,
         "train": Train, "run": Run}
OPTIONAL_FIELDS = {
    name: {f.name: f.default for f in fields(part)
           if f.kw_only and (name != "selfplay" or f.name not in OPTIONAL_SELFPLAY)}
    for name, part in PARTS.items()
}
FILES = dict(zip(PARTS, ("env.cfg", "net.cfg", "selfplay.cfg", "train.cfg", "run.cfg")))
SCHEDULES = {"constant", "cosine", "power_law", "piecewise_hold_cosine"}
EMA_INTERVALS = {"step", "update"}
CR_SLOT_KL_INITIAL = 0.025
CR_ATTENTION_ARCHES = {"battlenet_v2", "battlenet_v3", "kata_hybrid"}
CR_ARCHES = {"battlenet", "battlenet_v4", "kata_nbt_conv"} | CR_ATTENTION_ARCHES
SURROGATES = {"ppo", "ripo", "ripo_factored", "neurd"}
MAGNETS = {"none", "uniform", "emagnet_rev", "emagnet_fwd", "window_rev",
           "window_fwd", "mix_rev", "rnad"}
LEAGUES = {"selfplay", "uniform_fsp", "stratified_pfsp", "league", "mixed_league", "p2sro"}
CHAMPIONS = tuple(sorted(path.stem for path in (ROOT / "spec" / "champions").glob("*.json")))
ENTROPY_MINIMA = {"lol": (.22, .45, .15), "cr": (.22, 1.0), "lol_toplane": (.22, .45, .15, .15)}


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
        data = {name: section(getattr(self, name)) for name in PARTS}
        if not self.environment.enable_bushes:
            del data["environment"]["enable_bushes"]
        if self.game != "lol_toplane":
            for key in ("start_level", "enable_shop"):
                del data["environment"][key]
        if self.run.max_snapshots is None:
            del data["run"]["max_snapshots"]
        settings = data["selfplay"]
        if self.selfplay.league_mode != "mixed_league" and all(settings[k] == v for k, v in OPTIONAL_SELFPLAY.items()):
            for key in OPTIONAL_SELFPLAY:
                del settings[key]
        for name, defaults in OPTIONAL_FIELDS.items():
            for key, default in defaults.items():
                if getattr(getattr(self, name), key) == default:
                    del data[name][key]
        return data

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
            raw = data[name]
            if isinstance(raw, dict):
                raw = {**OPTIONAL_FIELDS[name], **raw}
            if name == "environment" and isinstance(raw, dict):
                raw = {"enable_bushes": False, **raw}
                if raw.get("game") != "lol_toplane":
                    raw = {"start_level": 1, "enable_shop": True, **raw}
            if name == "run" and isinstance(raw, dict):
                raw = {"max_snapshots": None, **raw}
            if (name == "selfplay" and isinstance(raw, dict) and raw.get("league_mode") != "mixed_league"
                    and OPTIONAL_SELFPLAY.keys().isdisjoint(raw)):
                raw = {**raw, **OPTIONAL_SELFPLAY}
            if not isinstance(raw, dict) or set(raw) != schema.keys():
                raise ValueError(f"Invalid fields in {name}")
            parts[name] = part(**{key: value(kind, raw[key], f"{name}.{key}")
                                 for key, kind in schema.items()})
        return cls(**parts).validate()

    def signature(self) -> dict:
        environment = self.serializable()["environment"]
        keys = {"lol": ("game", "champions"), "cr": ("game", "deck", "pool"),
                "lol_toplane": ("game", "limit", "start_level", "enable_shop")}[self.game]
        if self.environment.enable_bushes:
            keys += ("enable_bushes",)
        return {
            "environment": {key: environment[key] for key in keys},
            "network": self.serializable()["network"],
            "prior_mode": self.selfplay.prior_mode,
        }

    def entropy_minima(self) -> tuple[float, ...]:
        return self.selfplay.entropy_targets or ENTROPY_MINIMA[self.game]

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
        require(e.game in GAMES, f"environment.game must be one of {GAMES}")
        require(n.arch in CR_ARCHES, f"network.arch must be one of {sorted(CR_ARCHES)}")
        require(e.game == "cr" or n.arch == "battlenet", "network.arch overrides require CR")
        require(e.timeout_value == -1 or 0 <= e.timeout_value <= 1, "timeout_value must be -1 or in [0, 1]")
        require(0 <= e.kill_time_bonus < 1, "kill_time_bonus must be in [0, 1)")
        require(e.game == "lol" or e.timeout_value == -1 and e.kill_time_bonus == 0,
                "timeout_value and kill_time_bonus require lol")
        if e.game != "lol_toplane":
            require(e.start_level == 1 and e.enable_shop, "start_level and enable_shop require lol_toplane")
        if e.enable_bushes:
            require(e.game == "lol" and e.champions == ("aatrox",), "Bush vision requires an Aatrox mirror")
            require(s.search_mode == "none", "Full-state search cannot act under fog of war")
        require(not t.compact_learner_entities or e.game == "cr", "compact_learner_entities requires CR")
        if e.game == "lol":
            require(e.champions and set(e.champions) <= set(CHAMPIONS)
                    and len(set(e.champions)) == len(e.champions), "Invalid LoL champion roster")
            require(n.layers <= 3, "LoL uses one to three recurrent layers")
            require(e.threads <= 256 and e.games <= 65536, "LoL batch exceeds native limits")
            require(n.entity_dim >= 16 and n.entity_dim % 4 == 0, "LoL entity_dim must be a multiple of 4")
            require(e.limit is None or e.limit > 0, "LoL limit must be positive")
            require(not t.cuda_graph, "cuda_graph is available for stateless CR inference")
            require(t.shape_weight == 0, "Dense shaping is available for CR BattleNet")
        elif e.game == "lol_toplane":
            require(e.champions == ("aatrox",), "Top lane requires an Aatrox mirror")
            require(1 <= e.start_level <= 11, "Top lane start_level must be in [1, 11]")
            require(e.limit is None or 0 < e.limit < (2**31 - 1) // 30, "Invalid top lane time limit")
            require(n.heads >= 1 and n.width % n.heads == 0, "Top lane width must be divisible by heads")
            require(not t.cuda_graph and t.shape_weight == t.auxiliary_weight == 0,
                    "Top lane requires terminal W/D/L training without CUDA graphs or auxiliary losses")
            require(s.prior_mode == "none", "Top lane has no game-specific prior")
        else:
            from .games.cr.catalog import CLASSIC_DECKS
            require(e.deck in {"classic6", "random"} or e.deck in CLASSIC_DECKS
                    and len(set(CLASSIC_DECKS[e.deck])) == 8, "Invalid CR deck")
            require(e.pool == "full112" or e.deck == "random" and e.pool == "classic32",
                    "CR pool can select classic32 for random decks or use full112")
            require(e.limit is None, "CR uses the engine's match duration")
            if n.arch != "kata_nbt_conv":
                require(n.heads >= 1 and n.width % n.heads == 0, "CR width must be divisible by heads")
            if n.arch in CR_ATTENTION_ARCHES:
                require(n.width // n.heads % 2 == 0, "CR rotary attention requires an even head width")
            require(not n.privileged_critic, "CR BattleNet uses a public critic")
        require(min(e.games, e.threads, n.width, n.layers) >= 1, "Invalid environment or network size")
        require(s.search_mode in {"none", "sm_mcts"}, "Unknown search_mode")
        require(s.cf_regret_weight >= 0, "cf_regret_weight must be nonnegative")
        require(s.prior_decay_updates >= 0, "prior_decay_updates must be nonnegative")
        require(0 <= s.slot_kl_tail <= CR_SLOT_KL_INITIAL,
                f"slot_kl_tail must be in [0, {CR_SLOT_KL_INITIAL}]")
        require(not s.slot_kl_tail or e.game == "cr" and s.prior_mode == "game_default" and s.prior_decay_updates > 0,
                "slot_kl_tail requires the scheduled CR game prior")
        if s.cf_regret_weight:
            require(e.game == "cr" or n.privileged_critic, "LoL counterfactual Q requires privileged_critic")
        if s.cf_regret_weight or s.league_mode == "mixed_league":
            require(s.search_mode == "none", "Mixed league and counterfactual regret require model-free play")
        if s.league_mode == "mixed_league":
            ratios = (s.selfplay_ratio, s.pfsp_ratio, s.exploiter_ratio)
            require(min(ratios) >= 0 and math.isclose(sum(ratios), 1, rel_tol=0, abs_tol=1e-12),
                    "Mixed league ratios must be nonnegative and sum to one")
            require(s.active_opponents >= sum(x > 0 for x in ratios[1:]),
                    "active_opponents must accommodate each enabled frozen opponent group")
        require(0 <= s.cheap_search_prob <= 1 and 0 <= s.search_cheap_sims <= s.search_full_sims
                and min(s.search_candidates, s.search_full_sims, s.search_temperature) > 0
                and s.search_policy_weight >= 0, "Invalid search budget, temperature or weight")
        require(t.behavior_temperature > 0 and 0 < t.vtrace_c_bar <= t.vtrace_rho_bar,
                "Expected a positive behavior temperature and 0 < vtrace_c_bar <= vtrace_rho_bar")
        if s.search_mode == "sm_mcts":
            require(e.game == "lol", "sm_mcts requires a LoL duel")
            require(not t.use_vtrace and t.behavior_temperature == 1,
                    "V-trace requires a model-free policy objective")
            require(s.magnet_mode != "rnad" or s.rnad_mode != "reward_transform",
                    "R-NaD reward-transform advantages require a model-free surrogate")
        require(s.surrogate in SURROGATES and s.magnet_mode in MAGNETS and s.league_mode in LEAGUES,
                "Unknown surrogate, magnet_mode or league_mode")
        require(s.prior_mode in {"none", "game_default"} and
                s.exploration in {"none", "entropy_floor", "entropy_barrier"}, "Invalid exploration or prior")
        require(s.rnad_mode in {"kl", "reward_transform"}, "Invalid R-NaD mode")
        for key, interval in (("magnet_ema_interval", s.magnet_ema_interval),
                              ("policy_ema_interval", t.policy_ema_interval)):
            require(interval in EMA_INTERVALS, f"{key} must be step or update")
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
        heads = len(ENTROPY_MINIMA[self.game])
        require(all(len(values) <= heads
                    for values in (s.magnet_head_scales, s.entropy_targets)), "Too many action head settings")
        require(s.exploration != "entropy_barrier" or len(self.entropy_minima()) == heads,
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
        require(0 < s.pfsp_ema_alpha <= 1, "pfsp_ema_alpha must be in (0, 1]")
        require(min(t.lr, t.grad_clip, t.minibatch, t.epochs, t.bptt, t.rollout_steps, t.lr_decay_updates) > 0
                and min(t.value_weight, t.auxiliary_weight, t.shape_weight, t.weight_decay, t.kl_target,
                        t.lr_hold_updates) >= 0, "Invalid training sizes, rates or weights")
        require(all(0 <= x <= 1 for x in (t.lr_floor, t.lambda_v, t.lambda_a, t.shape_gamma, t.policy_ema)),
                "Expected training fractions in [0, 1]")
        require(len(t.event_lambdas) in (0, 2) and all(0 <= x <= 1 for x in t.event_lambdas),
                "event_lambdas must be empty or contain idle and active fractions in [0, 1]")
        require(min(t.kl_target_low, t.kl_target_high) >= 0
                and (t.kl_target_high == 0 or t.kl_target_low <= t.kl_target_high), "Invalid KL targets")
        require(not (t.kl_target and (t.kl_target_low or t.kl_target_high)),
                "kl_target cannot be combined with kl_target_low or kl_target_high")
        require(t.kl_lr_up >= 1 and 0 < t.kl_lr_down <= 1, "Invalid KL learning rate multipliers")
        require(0 < t.lr_scale_min <= 1 <= t.lr_scale_max, "Invalid learning rate scale bounds")
        require(min(t.anchor_beta, t.kl_limit, t.shape_hold_updates, t.shape_decay_updates) >= 0,
                "Anchor KL and shaping settings must be nonnegative")
        require(t.auxiliary_weight == 0 or n.auxiliary, "auxiliary_weight requires network.auxiliary")
        require(r.seed >= 0 and r.snapshot_every > 0 and r.eval_pairs > 0 and r.eval_every >= 0,
                "Invalid seed or publication intervals")
        require(r.max_snapshots is None or r.max_snapshots >= 2, "max_snapshots needs room for initial and latest")
        validate_budget(r.updates, r.max_hours)
        require(r.device == "cpu" or r.device == "cuda" or
                (r.device.startswith("cuda:") and r.device[5:].isdecimal()), "Invalid run.device")
        return self


def validate_budget(updates: int | None, max_hours: float | None) -> None:
    if updates is not None and updates < 0:
        raise ValueError("updates must be nonnegative")
    if max_hours is not None and (not math.isfinite(max_hours * 3600) or max_hours <= 0):
        raise ValueError("max_hours must be finite and positive")
