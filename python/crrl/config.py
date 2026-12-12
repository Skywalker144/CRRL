"""Typed, normalized configuration shared by the launcher and checkpoints."""

from dataclasses import asdict, dataclass, field, fields
import math
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from .games.cr.catalog import CLASSIC_DECKS

@dataclass(frozen=True)
class Environment:
    deck: str = "xbow"
    pool: str = "full112"
    games: int = 32
    threads: int = 4


@dataclass(frozen=True)
class Network:
    width: int = 256
    layers: int = 4
    heads: int = 8
    auxiliary: bool = True
    arch: str = field(default="battlenet_v4", kw_only=True)
    memory_mode: str = field(default="stateless", kw_only=True)
    enemy_elixir_input: bool | None = field(default=None, kw_only=True)
    frame_hidden: int = field(default=256, kw_only=True)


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
    pfsp_power: float = 2.0
    pfsp_epsilon: float = 0.01
    pfsp_ema_alpha: float = 0.04
    pfsp_adaptive: bool = field(default=False, kw_only=True)
    historical_ratio_min: float = field(default=0.25, kw_only=True)
    historical_ratio_max: float = field(default=0.65, kw_only=True)
    pfsp_target_score: float = field(default=0.55, kw_only=True)
    pfsp_adaptive_gain: float = field(default=1.5, kw_only=True)
    pfsp_forget_rate: float = field(default=0.0, kw_only=True)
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
    selfplay_ratio: float = field(default=0.40, kw_only=True)
    pfsp_ratio: float = field(default=0.35, kw_only=True)
    exploiter_ratio: float = field(default=0.25, kw_only=True)
    cf_regret_weight: float = field(default=0.0, kw_only=True)
    prior_decay_updates: int = field(default=0, kw_only=True)
    slot_kl_tail: float = 0.0
    magnet_warmup_uniform: bool = field(default=False, kw_only=True)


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
    cap_wait_cost_per_second: float = field(default=0.0, kw_only=True)
    cap_wait_grace_seconds: float = field(default=1.0, kw_only=True)
    cap_wait_mode: str = field(default="linear", kw_only=True)
    critic_lr: float = field(default=1e-4, kw_only=True)
    critic_epochs: int = field(default=2, kw_only=True)
    critic_minibatch: int = field(default=512, kw_only=True)
    critic_margin_weight: float = field(default=0.25, kw_only=True)
    critic_shape_weight: float = field(default=0.25, kw_only=True)
    cycle_easy_weight: float = field(default=1., kw_only=True)
    entity_displacement_scope: str = field(default="legacy", kw_only=True)
    spatial_pos_weights: tuple[float, ...] = field(default=(8., 8., 8.), kw_only=True)
    recurrent_chunk_len: int = field(default=32, kw_only=True)
    recurrent_burn_in: int = field(default=0, kw_only=True)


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
FILES = dict(zip(PARTS, ("env.cfg", "net.cfg", "selfplay.cfg", "train.cfg", "run.cfg")))
SCHEDULES = {"constant", "cosine", "power_law", "piecewise_hold_cosine"}
EMA_INTERVALS = {"step", "update"}
CR_SLOT_KL_INITIAL = 0.025
SURROGATES = {"ppo", "ripo", "ripo_factored", "neurd"}
LEGACY_PFSP_FIELDS = frozenset({
    "pfsp_adaptive", "historical_ratio_min", "historical_ratio_max",
    "pfsp_target_score", "pfsp_adaptive_gain", "pfsp_forget_rate",
})
V5_AUX_FIELDS = {"cycle_easy_weight", "entity_displacement_scope", "spatial_pos_weights"}
V5_FIELDS = {
    "network": {"memory_mode", "enemy_elixir_input"},
    "train": V5_AUX_FIELDS | {"critic_lr", "critic_epochs", "critic_minibatch", "critic_margin_weight", "critic_shape_weight"},
}
FRAME_FIELDS = {"network": {"frame_hidden"},
                "train": {"recurrent_chunk_len", "recurrent_burn_in"}}


def inactive_fields(section, arch, mode):
    result = set() if arch == "battlenet_v5" else set(V5_FIELDS.get(section, ()))
    if arch != "battlenet_v5" or mode != "frame_lstm":
        result.update(FRAME_FIELDS.get(section, ()))
    return result

MAGNETS = {"none", "uniform", "emagnet_rev", "emagnet_fwd", "window_rev",
           "window_fwd", "mix_rev", "rnad"}
LEAGUES = {"selfplay", "uniform_fsp", "pfsp", "league", "mixed_league", "p2sro"}
ENTROPY_MINIMA = (.22, 1.0)


@dataclass(frozen=True)
class Config:
    environment: Environment
    network: Network
    selfplay: SelfPlay
    train: Train
    run: Run

    def serializable(self) -> dict:
        v5 = self.network.arch == "battlenet_v5"
        data = {name: {key: list(value) if isinstance(value, tuple) else value
                       for key, value in asdict(getattr(self, name)).items()
                       if key not in inactive_fields(name, self.network.arch, self.network.memory_mode)}
                for name in PARTS}
        if v5:
            data["network"]["enemy_elixir_input"] = self.enemy_elixir_input()
        return data

    def enemy_elixir_input(self) -> bool:
        setting = self.network.enemy_elixir_input
        return self.network.memory_mode == "stateless" if setting is None else setting

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        if not isinstance(data, dict) or set(data) != PARTS.keys():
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

        network = data["network"] if isinstance(data["network"], dict) else {}
        parts = {}
        for name, part in PARTS.items():
            schema = get_type_hints(part)
            for key in inactive_fields(name, network.get("arch"), network.get("memory_mode")):
                del schema[key]
            raw = data[name]
            # Checkpoints written before log_play used the linear loss.
            optional = (LEGACY_PFSP_FIELDS if part is SelfPlay else
                        ({"cap_wait_mode"} | V5_AUX_FIELDS) if part is Train else ())
            if (not isinstance(raw, dict) or set(raw) - schema.keys()
                    or schema.keys() - raw.keys() - set(optional)):
                raise ValueError(f"Invalid fields in {name}")
            parts[name] = part(**{key: value(schema[key], item, f"{name}.{key}")
                                 for key, item in raw.items()})
        return cls(**parts).validate()

    def training_config(self) -> dict:
        data = self.serializable()
        for key in ("device", "updates", "max_hours", "snapshot_every", "eval_every", "auto_plot"):
            del data["run"][key]
        if self.selfplay.league_mode != "mixed_league":
            del data["run"]["max_snapshots"]
        del data["environment"]["threads"]
        return data

    def signature(self) -> dict:
        return {"network": self.serializable()["network"],
                "prior_mode": self.selfplay.prior_mode,
                "wait_reference": ((0.94 if self.selfplay.prior_decay_updates else 0.93)
                                   if self.selfplay.prior_mode == "game_default" else None)}

    def entropy_minima(self) -> tuple[float, ...]:
        return self.selfplay.entropy_targets or ENTROPY_MINIMA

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
        require(n.arch in {"battlenet_v4", "battlenet_v5"}, "Unknown network.arch")
        if n.arch == "battlenet_v5":
            require(n.memory_mode in {"stateless", "event_lstm", "frame_lstm"}, "Unknown network.memory_mode")
            require(n.memory_mode == "stateless" or not self.enemy_elixir_input(),
                    f"{n.memory_mode} requires enemy_elixir_input = false")
            require(0 <= t.cycle_easy_weight <= 1, "cycle_easy_weight must be in [0, 1]")
            require(t.entity_displacement_scope in {"legacy", "mobile_characters"},
                    "Invalid entity_displacement_scope")
            require(len(t.spatial_pos_weights) == 3 and min(t.spatial_pos_weights) > 0,
                    "spatial_pos_weights requires three positive weights")
            require(n.heads > 0 and n.width == 32 * n.heads, "BattleNetV5 requires head dimension 32")
            require(min(t.critic_lr, t.critic_epochs, t.critic_minibatch, t.value_weight) > 0
                    and min(t.critic_margin_weight, t.critic_shape_weight) > 0, "Invalid V5 Critic settings")
        for name in V5_FIELDS:
            part, default = getattr(self, name), PARTS[name]()
            require(all(getattr(part, k) == getattr(default, k)
                        for k in inactive_fields(name, n.arch, n.memory_mode)),
                    "V5 and recurrent configuration fields require their matching network mode")
        if n.memory_mode == "frame_lstm":
            require(all(type(value) is int for value in (n.frame_hidden, t.recurrent_chunk_len, t.recurrent_burn_in))
                    and n.frame_hidden > 0 and 0 < t.recurrent_chunk_len <= t.minibatch
                    and 0 <= t.recurrent_burn_in < t.recurrent_chunk_len,
                    "Expected positive frame_hidden and chunk length, with burn-in shorter than a chunk")
            require(not (s.magnet_mode.startswith("emagnet_") and s.magnet_ema_interval == "step"),
                    "frame_lstm requires magnet_ema_interval = update with EMAgnet")
        require(e.deck in {"classic6", "random"} or e.deck in CLASSIC_DECKS, "Invalid CR deck")
        require(e.pool == "full112" or e.deck == "random" and e.pool == "classic32",
                "CR pool can select classic32 for random decks or use full112")
        require(n.heads >= 1 and n.width % n.heads == 0, "CR width must be divisible by heads")
        require(min(e.games, e.threads, n.width, n.layers) >= 1, "Invalid environment or network size")
        require(s.cf_regret_weight >= 0, "cf_regret_weight must be nonnegative")
        require(s.prior_decay_updates >= 0, "prior_decay_updates must be nonnegative")
        require(0 <= s.slot_kl_tail <= CR_SLOT_KL_INITIAL,
                f"slot_kl_tail must be in [0, {CR_SLOT_KL_INITIAL}]")
        require(not s.slot_kl_tail or s.prior_mode == "game_default" and s.prior_decay_updates > 0,
                "slot_kl_tail requires the scheduled CR game prior")
        if s.league_mode == "mixed_league":
            ratios = (s.selfplay_ratio, s.pfsp_ratio, s.exploiter_ratio)
            require(min(ratios) >= 0 and math.isclose(sum(ratios), 1, rel_tol=0, abs_tol=1e-12),
                    "Mixed league ratios must be nonnegative and sum to one")
            require(s.active_opponents >= sum(x > 0 for x in ratios[1:]),
                    "active_opponents must accommodate each enabled frozen opponent group")
        require(t.behavior_temperature >= 0.05, "Training behavior_temperature must be at least 0.05")
        require(0 < t.vtrace_c_bar <= t.vtrace_rho_bar <= 1,
                "Expected 0 < vtrace_c_bar <= vtrace_rho_bar <= 1")
        require(min(t.cap_wait_cost_per_second, t.cap_wait_grace_seconds) >= 0,
                "Cap WAIT cost and grace must be nonnegative")
        require(t.cap_wait_mode in {"linear", "log_play"}, "Unknown train.cap_wait_mode")
        require(s.surrogate in SURROGATES and s.magnet_mode in MAGNETS and s.league_mode in LEAGUES,
                "Unknown surrogate, magnet_mode or league_mode")
        require(s.prior_mode in {"none", "game_default"} and
                s.exploration in {"none", "entropy_floor", "entropy_barrier"}, "Invalid exploration or prior")
        require(s.rnad_mode in {"kl", "reward_transform"}, "Invalid R-NaD mode")
        for key, interval in (("magnet_ema_interval", s.magnet_ema_interval),
                              ("policy_ema_interval", t.policy_ema_interval)):
            require(interval in EMA_INTERVALS, f"{key} must be step or update")
        require(s.magnet_schedule in SCHEDULES and t.lr_schedule in SCHEDULES, "Unknown schedule")
        require(s.oracle_init in {"prd_sample", "best", "latest", "scratch"}, "Unknown oracle_init")
        require(0 < s.ppo_epsilon <= 1 and min(s.ripo_delta, s.ripo_epsilon_max, s.beta_neurd) > 0
                and s.neurd_ratio_cap >= 1, "Invalid surrogate clipping settings")
        require(0 < s.magnet_tau <= 1 and 0 < s.rnad_alpha <= 1 and s.magnet_warmup >= 0,
                "Invalid magnet blending or warmup")
        require(s.mix_fractions and all(0 < f < 1 for f in s.mix_fractions)
                and len(set(s.mix_fractions)) == len(s.mix_fractions), "Expected distinct mix_fractions in (0, 1)")
        require(min(s.magnet_alpha, s.magnet_damping, s.exploration_alpha,
                    *s.magnet_head_scales, *s.entropy_targets) >= 0, "Negative regularization setting")
        heads = len(ENTROPY_MINIMA)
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
        require(0 <= s.historical_ratio_min <= s.historical_ratio_max <= 1,
                "Invalid historical ratio bounds")
        require(not s.pfsp_adaptive or s.historical_ratio_min <= s.historical_ratio <= s.historical_ratio_max,
                "The base historical ratio must be within the adaptive bounds")
        require(0 < s.pfsp_target_score < 1 and s.pfsp_adaptive_gain >= 0 and 0 <= s.pfsp_forget_rate < 1,
                "Invalid PFSP adaptation or forgetting settings")
        require(s.league_mode == "pfsp" or not (s.pfsp_adaptive or s.pfsp_forget_rate > 0),
                "Adaptive historical ratio and forgetting require league_mode=pfsp")
        require(min(t.lr, t.grad_clip, t.minibatch, t.epochs, t.lr_decay_updates) > 0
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
