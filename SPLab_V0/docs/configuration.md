# Configuration and experiment directories

| File | Responsibility |
| --- | --- |
| `env.cfg` | Game, roster or deck, workers and environment count |
| `net.cfg` | Policy width, depth, attention and critic |
| `selfplay.cfg` | Surrogate, search budgets, magnet, exploration, prior, opponent pool and oracle parameters |
| `train.cfg` | Rollout, behavior temperature, BPTT, minibatch, optimizer, deployment EMA, returns, precision and auxiliary loss |
| `run.cfg` | Seed, device, budget, deployment snapshots, evaluation and plots |

The frozen dataclasses are the setting registry and source of defaults. The parser merges display groups into each file's key namespace. A duplicate definition in that namespace or an unknown key fails with the source location. `@include path` and `@include = path` expand relative to the containing file in encounter order. Each file's `.cfg.local` applies after its includes and assignments. Parent directories are inherited through explicit includes.

`configs/baseline_ppo` is a complete profile. `configs/games` supplies shared environment and network settings. The game and algorithm profiles include those settings and override only their variant. The following `selfplay.cfg` composes NeuRD, R-NaD and the entropy barrier.

```ini
@include ../games/lol/selfplay.cfg
@include ../algorithms/surrogate_neurd.cfg
@include ../algorithms/magnet_rnad.cfg
@include ../algorithms/prior_entropy_barrier.cfg

[exploration]
entropy_targets = 0.22, 0.45, 0.15
```

LoL duel head order is command, direction, distance. Top lane adds a fourth head for shop items. CR head order is command, position. The barrier fragment uses game-specific entropy targets by default. Profile output maps from `configs/<path>` to `data/<path>`. External profiles supply `--run-dir` or `run_dir` in `run.cfg`. A configured path is relative to the file containing the setting. `updates` is a total committed update number. `max_hours` is accumulated run time bounded at committed updates. Both `--hours` and `--max-hours` set this budget. Command-line values override profile budgets.

The optional run argument `--allocator-limit-mib` sets a process-local CUDA allocator budget before model construction. GPU context and driver allocations use additional memory. The budget applies independently on every launch and resume. [Measured host configurations](pipeline_tuning.md)

The optional `[checkpoints] max_snapshots` setting keeps the initial deployment and the newest publications within the cap. In mixed leagues it also caps the matchmaking archive independently. The Aatrox, bushes, X-Bow and top-lane mixed league profiles use 32 entries per set. Metrics and evaluation records accumulate for the full run. Use a new output directory when changing retention, since the retained opponents affect matchmaking.

`--weights` loads compatible policy weights to start a new run. `--resume` requires an identical effective configuration and restores committed learner and deployment weights, update and optimizer-step counts, optimizer, learning-rate controller, magnet, population, opponent statistics, and random generator state. Fresh simulator sessions draw seeds from the restored run RNG. LoL carries live duels between updates within a process and starts fresh duels when the process resumes. Runs save their effective `config.json`, Git and platform metadata in `source.json`, a source archive, an update journal, metrics and published checkpoints.

`magnet_ema_interval` in `selfplay.cfg` and `policy_ema_interval` in `train.cfg` both default to `update`. The explicit `step` setting measures decay in optimizer steps. `magnet_tau` is the incoming learner weight, while `policy_ema` is the retained deployment weight. `ema_warmup` uses the sample count at the selected cadence. `pfsp_ema_alpha` in `selfplay.cfg` is the incoming weight of each completed match score. The setting registry contains the shared defaults. [Settings](../python/splab/config.py) · [Algorithm semantics](algorithms.md)

## Experiments

`exp.cfg` defines `[experiment]` settings `updates`, `max_hours`, `gpus` and `shared_init`. `[arms]` maps names to complete profiles. `[evaluation]` can point at an independent `eval.cfg`. Example arms and an evaluation are in [the example directory](../configs/autoexp_example/).

`shared_init = true` groups arms by compatible game, architecture and prior parameterization. Arms within a group use a common seed and initial policy checkpoint. The scheduler holds an experiment lease, gives each worker one GPU slot, writes per-arm logs and skips arms whose committed updates and final publication meet the budget. SIGINT or SIGTERM requests that running workers finish and commit their current update. A repeated launch resumes the same plan. Configure separate output directories when comparing different run identities.

A GPU slot accepts a local index or CUDA UUID, or `ssh://host:gpu`. For example, `gpus = 0, ssh://sky-5090:0` gives each worker its own device zero. SSH uses noninteractive authentication and runs the version's launcher on the worker. Install matching source, native extensions and runtime dependencies on each host. Profiles must resolve identically at the same absolute paths. Mount the coordinator's experiment work directory read/write at the same path on every worker, with working POSIX locks and atomic rename. Shared initialization, journals, checkpoints and publications then become visible to the scheduler directly. A remote worker checks for the coordinator's plan before starting. AutoElo runs on the coordinator's first local slot or its current device when all training slots use SSH.
