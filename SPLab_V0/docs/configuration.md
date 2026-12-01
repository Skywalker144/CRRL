# Configuration and experiment directories

| File | Responsibility |
| --- | --- |
| `env.cfg` | Game, roster or deck, workers and environment count |
| `net.cfg` | Policy width, depth, attention and critic |
| `selfplay.cfg` | Surrogate, magnet, exploration, prior, opponent pool and oracle parameters |
| `train.cfg` | Rollout, BPTT, minibatch, optimizer, returns, precision and auxiliary loss |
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

LoL head order is command, direction, distance. CR head order is command, position. The barrier fragment uses game-specific entropy targets by default. Profile output maps from `configs/<path>` to `data/<path>`. External profiles supply `--run-dir` or `run_dir` in `run.cfg`. A configured path is relative to the file containing the setting. `updates` is a total committed update number. `max_hours` is accumulated run time bounded at committed updates. Command-line values override profile budgets.

`--weights` loads compatible policy weights to start a new run. `--resume` restores committed optimizer, learning rate controller, model, magnet, population and random generator state. Each update deterministically seeds fresh simulators from the run RNG. Runs save their effective `config.json`, Git and platform metadata in `source.json`, a source archive, an update journal, metrics and published checkpoints.

## Experiments

`exp.cfg` defines `[experiment]` settings `updates`, `max_hours`, `gpus` and `shared_init`. `[arms]` maps names to complete profiles. `[evaluation]` can point at an independent `eval.cfg`. Example arms and an evaluation are in [the example directory](../configs/autoexp_example/).

`shared_init = true` groups arms by compatible game, architecture and prior parameterization. Arms within a group use a common seed and initial policy checkpoint. The scheduler holds an experiment lease, gives each worker one GPU slot, writes per-arm logs and skips arms whose committed updates and final publication meet the budget. SIGINT or SIGTERM requests that running workers finish and commit their current update. A repeated launch resumes the same plan. Configure separate output directories when comparing different run identities.
