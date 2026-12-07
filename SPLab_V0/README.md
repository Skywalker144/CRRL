# SPLab V0

SPLab runs two-player, zero-sum self-play experiments for LoL arena duels, Aatrox top lane and Clash Royale M1 Battle. They share the profile format, policy objectives, magnets, league schedulers and evaluation commands. Each simulator loads independently.

## Start here

Run these commands from this version directory.

```bash
CONFIG_DIR=configs/lol_aatrox_emagnet bash scripts/run.sh check-config
CONFIG_DIR=configs/cr_xbow_emagnet bash scripts/run.sh --updates 10 --dry-run
CONFIG_DIR=configs/autoexp_example bash scripts/autoexp.sh --dry-run
```

Build the LoL duel and top-lane extensions with `bash scripts/build.sh --lol`. For CR, `bash scripts/build.sh --cr` builds the observation packer. CR requires an installed crforge Python bridge, Java runtime and pinned card tables.

```bash
bash scripts/run.sh run --config configs/lol_aatrox_emagnet --updates 500
bash scripts/run.sh run --config configs/lol_aatrox_emagnet --updates 750 --resume
bash scripts/run.sh plot --run-dir data/lol_aatrox_emagnet
bash scripts/web.sh lol --device cpu
bash scripts/web.sh cr --device cpu
```

## Pure self-play experiments

The Aatrox and X-Bow mixed leagues train Main against live self-play, historical Main snapshots and exploiters. Their actors choose actions from seat observations. To train the optional privileged all-command Q head, include `../algorithms/explore_cf_regret.cfg` in the league profile's `selfplay.cfg.local` and use a separate run directory. The training checkpoint contains the critic. The deployed policy takes only public inputs. [Matchmaking and objectives](docs/algorithms.md)

```bash
bash scripts/run.sh check-config --config configs/lol_aatrox_league
bash scripts/run.sh check-config --config configs/lol_aatrox_bushes
bash scripts/run.sh check-config --config configs/lol_toplane_1v1
bash scripts/run.sh check-config --config configs/cr_xbow_league
bash scripts/sync_5090.sh --dry-run --build
bash scripts/autoexp.sh --config configs/exp_lol_selfplay --dry-run
bash scripts/autoexp.sh --config configs/exp_cr_selfplay --dry-run
```

Each experiment gives four arms a common initialization and four hours per arm. The comparisons cover EMAgnet with PFSP, tempered V-trace at 1.15, NeuRD with R-NaD, and the mixed league. Final cross-play uses 24 side-balanced pairs per matchup for LoL and 32 for CR. The Q bonus defaults to zero in all four arms.

The Aatrox bushes profile enables fog of war and trains its privileged Q head with a regret weight of 0.05. Run `bash scripts/run.sh run --config configs/checks/lol_bushes_smoke --updates 2` for the small BF16 check. [Vision rules and observation fields](docs/lol.md#aatrox-bush-vision)

For an overnight run, use `bash scripts/run.sh run --config configs/lol_aatrox_league --hours 8` on the LoL worker or replace the profile with `configs/cr_xbow_league` on the CR worker. Reuse that command with `--resume` after interruption. Each run writes `PROGRESS.md` and `plots/league.png` under its own output directory. [League diagnostics](docs/evaluation.md#mixed-league-diagnostics)

The local RTX 5080 X-Bow and sky-5090 Aatrox launch commands use dedicated host profiles. The 5080 launch sets a 5,400 MiB CUDA allocator budget. [Host measurements and overnight commands](docs/pipeline_tuning.md)

For X-Bow PFSP, `bash scripts/run.sh run --config configs/cr_xbow_emagnet_compact --updates 10` starts an independent run in `data/cr_xbow_emagnet_compact`. This profile skips trailing empty entity slots in learner minibatches. [RTX 5090 throughput and numerical checks](docs/pipeline_tuning.md#wall-clock-throughput-on-the-rtx-5090)

The top-lane profile combines RIPO, EMAgnet, mixed matchmaking and a privileged all-command Q head. Run `bash scripts/run.sh run --config configs/checks/lol_toplane_smoke` for one CUDA update and a paired LaneBot evaluation. [Top-lane rules and training](docs/lol_toplane.md)

The sync helper sends tracked working-tree files by default. Use `bash scripts/sync_5090.sh --uncommitted --dry-run --build` to preview the working tree offline, including untracked source files, profile overlays and vendored web modules. The preview excludes run data, checkpoints, shared objects and caches. Removing `--dry-run` transfers the listed contents and builds both LoL extensions and the CR packer on the worker. Multi-host experiments need the same absolute checkout path, matching runtimes, and a shared experiment output directory with POSIX locks and atomic rename. Omit `--dry-run` from an experiment command to launch on the local GPU and `sky-5090`. [Experiment configuration](docs/configuration.md)

The optional full-state LoL search research profile has its own entry point at `configs/lol_aatrox_search`. [Search assumptions](docs/algorithms.md#lol-simultaneous-move-search)

## Task routing

| Task | Documentation | Source |
| --- | --- | --- |
| Compose a profile, share initialization or resume an experiment | [Configuration](docs/configuration.md) | [Profiles](python/splab/profiles.py), [scheduler](python/splab/experiment.py) |
| Profile GPU training phases or launch the 5080 CR and 5090 LoL hosts | [Pipeline measurements and launch commands](docs/pipeline_tuning.md) | [CUDA profiler](scripts/profile_pipeline.py), [host profiles](configs/hosts/) |
| Inspect objectives, KL, exploration or PSRO | [Algorithms](docs/algorithms.md) | [Core](python/splab/core/) |
| Play paired matches or compare experiment arms | [Evaluation](docs/evaluation.md) | [Match and tournament](python/splab/evaluation.py), [AutoElo](python/splab/autoelo.py) |
| Change LoL engine rules, roster or workbench | [LoL](docs/lol.md) | [Arena](cpp/lol_arena/), [specs](spec/), [adapter](python/splab/games/lol/) |
| Train or inspect an Aatrox top-lane match | [Top lane](docs/lol_toplane.md) | [Engine](cpp/lol_toplane/), [adapter](python/splab/games/lol_toplane/), [profile](configs/lol_toplane_1v1/) |
| Change CR decks, networks, runtime or browser play | [CR](docs/cr.md) | [Adapter](python/splab/games/cr/), [X-Bow architecture experiment](configs/exp_cr_v4_long/), [browser](web/cr/) |

## Verification

```bash
export PYTHONPATH="$PWD/python"
bash scripts/build.sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/sky/miniconda3/envs/pytorch/bin/python -m pytest -q tests/
PYTHONPATH="$PWD/python" /home/sky/miniconda3/envs/pytorch/bin/python \
  scripts/benchmark_lol_search.py data/lol_aatrox_search/latest.pt --pairs 4 --sims 32
```

The integration tests require an available CUDA device and their respective native runtimes. Pytest markers `native_lol`, `native_cr` and `gpu` allow independent selection. The benchmark plays both seats for each seed, reports W/D/L and times synchronized decisions for search and direct policy play.
