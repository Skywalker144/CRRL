# Configuration and experiment directories

| File | Responsibility |
| --- | --- |
| `env.cfg` | Deck selection, pool, workers and environment count |
| `net.cfg` | Policy width, depth, attention and auxiliary heads |
| `selfplay.cfg` | Surrogate, magnet, exploration, prior, opponent pool and oracle parameters |
| `train.cfg` | Rollout, behavior temperature, minibatch, optimizer, deployment EMA, returns, precision and auxiliary loss |
| `run.cfg` | Seed, device, budget, deployment snapshots, evaluation and plots |

The frozen dataclasses are the setting registry and source of defaults. The parser merges display groups into each file's key namespace. A duplicate definition in that namespace or an unknown key fails with the source location. `@include path` and `@include = path` expand relative to the containing file in encounter order. Each file's `.cfg.local` applies after its includes and assignments. Parent directories are inherited through explicit includes.

`configs/baseline_ppo` is a complete profile. `configs/games` supplies shared environment and network settings. CR profiles include those settings and override only their variant. The following `selfplay.cfg` composes NeuRD, R-NaD and the entropy barrier.

```ini
@include ../games/cr/selfplay.cfg
@include ../algorithms/surrogate_neurd.cfg
@include ../algorithms/magnet_rnad.cfg
@include ../algorithms/prior_entropy_barrier.cfg

[exploration]
entropy_targets = 0.22, 1.0
```

CR head order is command, position. The barrier fragment uses game-specific entropy targets by default. Profile output maps from `configs/<path>` to `data/<path>`. External profiles supply `--run-dir` or `run_dir` in `run.cfg`. A configured path is relative to the file containing the setting. `updates` is a total committed update number. `max_hours` is accumulated run time bounded at committed updates. Both `--hours` and `--max-hours` set this budget. Command-line values override profile budgets.

The optional run argument `--allocator-limit-mib` sets a process-local CUDA allocator budget before model construction. GPU context and driver allocations use additional memory. The budget applies independently on every launch and resume. The CUDA frozen-policy cache checks both this budget and device free memory. It leaves at least 8 GiB of training headroom, increasing with minibatch size. [Pipeline profiling](pipeline_tuning.md)

The optional `[checkpoints] max_snapshots` setting keeps the initial deployment and the newest publications within the cap. In mixed leagues it also caps the matchmaking archive independently. The X-Bow mixed league profile uses 32 entries per set. Metrics and evaluation records accumulate for the full run. Use a new output directory when changing retention, since the retained opponents affect matchmaking.

V5 profiles set `arch = battlenet_v5` and choose `memory_mode = stateless`, `event_lstm` or `frame_lstm`. The stateless X-Bow profile uses the simulator's public opposing-bar estimate. Both recurrent modes require `enemy_elixir_input = false`. All three X-Bow V5 profiles use 512-frame actor minibatches, `auxiliary_weight = 0.35` and compact learner entity batches. The Critic uses `critic_lr`, `critic_epochs`, `critic_minibatch`, `critic_margin_weight` and `critic_shape_weight`. For V5, `value_weight` weights the primary Critic head. V5-only fields are part of the effective configuration and are validated against the selected architecture. [V5 X-Bow settings](../configs/cr_xbow_v5_stateless/) · [Setting registry](../python/crrl/config.py)

V5 accepts three additional `[loss]` fields in `train.cfg`. Older checkpoints use the defaults below. These fields participate in full resume checks and leave the policy signature unchanged. Changing a loss setting requires a separate output. V4 profiles reject all three fields. See [learner supervision](cr.md#learner-supervision).

| Field | Default | Allowed values |
| --- | --- | --- |
| `cycle_easy_weight` | `1.0` | A finite number from 0 through 1 |
| `entity_displacement_scope` | `legacy` | `legacy` or `mobile_characters` |
| `spatial_pos_weights` | `8, 8, 8` | Three finite positive numbers in building, air, ground order |

The `[loss]` setting `cap_wait_mode` accepts `linear` or `log_play`. The default and legacy checkpoint value is `linear`. The X-Bow V5 profiles use `log_play` at 0.00012 per second after 1.5 seconds of eligibility. The mode and its cost and grace settings are part of the effective training configuration. Use a separate run when changing them. [Regularizer semantics](algorithms.md#surrogate-and-regularization)

`frame_lstm` uses `frame_hidden = 256`, `recurrent_chunk_len = 32` and `recurrent_burn_in = 0` by default. At `minibatch = 512`, each learner step groups up to 16 independent chunks. Positive burn-in replays up to that many earlier frames under current weights without backpropagation. It must be shorter than a chunk. With `frame_lstm`, EMAgnet requires `magnet_ema_interval = update` so each reference's cached trajectory corresponds to a single weight version. [Frame profile](../configs/cr_xbow_v5_frame_lstm/)

`--weights` loads compatible policy weights to start a new run. `--resume` checks the effective training configuration and restores committed learner and deployment weights, update and optimizer-step counts, optimizer, learning-rate controller, magnet, population, opponent statistics, and random generator state. The crforge worker count (`environment.threads`) can be overridden in `env.cfg.local` on each host. Batch sizes, precision, CUDA graph mode, entity compaction and evaluation pair count must match the recorded configuration. Mixed League also checks `max_snapshots` because archive retention affects matchmaking. Fresh simulator sessions draw seeds from the restored run RNG. Each update starts a fresh batch of CR episodes. Runs save their effective `config.json`, Git and platform metadata in `source.json`, a source archive, an update journal, metrics and published checkpoints.

Recovery checks each active learner's local update, embedded policy update and role. The initial `source.json` and `source.tar.gz` stay in place. Each successful restoration adds a file under `resumes/` with the restored and next updates, full checkpoint and configuration hashes, source and archive hashes, Git status, runtime libraries, GPU and packing backend. Matching source content reuses the original or a content-addressed archive in `sources/`. Older initial snapshots without a source hash remain intact. A legacy external initialization receipt matching only the first MiB fails validation. Use a separately authenticated source and a fresh output for that initialization.

Metric recovery validates the full file before replacing it atomically. It warns about historical gaps or an incomplete final JSON record without a newline. Invalid complete records, duplicate updates and reversed updates abort recovery. The committed journal supplies the last record.

Before publishing the initial source snapshot, the run records the effective configuration and initialization weights in `initialization.json`. If startup stops before writing `config.json`, `--resume` uses that receipt to validate the configuration and recover the original source metadata from the archive when needed.

Use a fresh output directory for V5 feature revision 2. Its integer pending cells, entity priorities and event inputs form part of the model contract. Existing V4 policies keep their model contract.

`magnet_ema_interval` in `selfplay.cfg` and `policy_ema_interval` in `train.cfg` both default to `update`. The explicit `step` setting measures decay in optimizer steps. `magnet_tau` is the incoming learner weight, while `policy_ema` is the retained deployment weight. `ema_warmup` uses the sample count at the selected cadence. `pfsp_ema_alpha` in `selfplay.cfg` is the incoming weight of each completed match score. The setting registry contains the shared defaults. [Settings](../python/crrl/config.py) · [Algorithm semantics](algorithms.md)

The `[league]` section supports `pfsp_adaptive` and `pfsp_forget_rate` for `league_mode = pfsp`. Adaptive mode uses `historical_ratio` as its base. It must fall within `historical_ratio_min` and `historical_ratio_max`. Tune the response with `pfsp_target_score` and `pfsp_adaptive_gain`. Forgetting defaults to zero and has its own rate per update. Legacy configurations and checkpoints load with the defaults for these six fields. The X-Bow V5 profiles share adaptive PFSP settings. Use a separate run when changing matchmaking settings. [X-Bow V5 profile](../configs/cr_xbow_v5_stateless/selfplay.cfg) · [Algorithm semantics](algorithms.md#opponent-scheduling)

## Experiments

`exp.cfg` defines `[experiment]` settings `updates`, `max_hours`, `gpus` and `shared_init`. `[arms]` maps names to complete profiles. `[evaluation]` can point at an independent `eval.cfg`. Example arms and an evaluation are in [the example directory](../configs/autoexp_example/).

`shared_init = true` groups arms by compatible network and prior parameterization. Arms within a group use a common seed and initial policy checkpoint. The scheduler holds an experiment lease, gives each worker one GPU slot, writes per-arm logs and skips arms whose committed updates and final publication meet the budget. SIGINT or SIGTERM requests that running workers finish and commit their current update. A repeated launch resumes the same plan. Configure separate output directories when comparing different run identities.

The X-Bow memory comparison pairs the V4 EMAgnet recipe with all three V5 recipes. The stateless V4 and V5 arms both read the public opposing-bar estimate. The recurrent V5 arms infer opposing resources from public frames and plays. Each architecture or mode has its own initialization group. The arms share the opening distribution and seed, and AutoElo links checkpoints by elapsed training time. [Experiment profile](../configs/exp_cr_xbow_v5_memory/)

A GPU slot accepts a local index or CUDA UUID, or `ssh://host:gpu`. For example, `gpus = 0, ssh://worker:0` gives each worker its own device zero. SSH uses noninteractive authentication and runs the repository launcher on the worker. Install matching source, native extensions and runtime dependencies on each host. Profiles must resolve identically at the same absolute paths. Mount the coordinator's experiment work directory read/write at the same path on every worker, with working POSIX locks and atomic rename. Shared initialization, journals, checkpoints and publications then become visible to the scheduler directly. A remote worker checks for the coordinator's plan before starting. AutoElo runs on the coordinator's first local slot or its current device when all training slots use SSH.
