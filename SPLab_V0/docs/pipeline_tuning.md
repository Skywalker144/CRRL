# CUDA training pipeline

The host profiles inherit the Aatrox and X-Bow mixed leagues. Each preserves the base profile's game count, minibatch, rollout horizon, BPTT, RIPO objective and EMAgnet schedule. The counterfactual regret weight is zero. Concurrency settings below use games / simulator threads / optimizer minibatch. Each host profile has its own default output directory.

With only update-boundary fences, LoL at 512/12/8192 measured 24,212 → 31,630 steps/s (+30.6%) and CR at 64/8/256 measured 2,289 → 2,414 steps/s (+5.5%). Before any trainer edits, the first detailed-clock baselines were 23,409.65 and 2,195.90 steps/s respectively. The CR boundary-only pair used `CUBLAS_WORKSPACE_CONFIG=:4096:8` on both implementations. The table remeasures that archived source with the final phase clock. The local evidence directories retain individual updates, configurations and source archives. [Measurement index](../data/pipeline_wave4/evidence.json)

## RTX 5080 measurements

Local measurements use the Core Ultra 7 265K (20 physical cores), 46 GiB RAM, RTX 5080, PyTorch 2.12.0+cu132, two OpenMP/MKL threads and seed 7301. Each process excludes its first update and measures the next three, one per league role. The phase table reports mean milliseconds per update. Rates divide the combined live game transitions or update count by combined wall time. A simultaneous decision by both seats counts as one environment step.

| Profile / implementation | Env step | H2D | Actor infer | Opponent infer | GAE / pack | Learner step | Other | Total ms | Env steps/s | Updates/h | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LoL before, 8192 | 80.83 | 114.32 | 466.93 | 443.64 | 821.31 | 692.39 | 188.91 | 2,808.33 | 23,336.28 | 1,281.90 | 3,385.53 |
| LoL after, 8192 | 78.96 | 111.95 | 466.99 | 434.62 | 172.58 | 691.49 | 174.51 | 2,131.10 | 30,752.15 | 1,689.27 | 3,417.11 |
| CR before, 1024 | — | — | — | — | — | — | — | OOM | — | — | — |
| CR before, 256 | 4,907.19 | 329.20 | 3,397.08 | 3,258.95 | 1,428.67 | 10,851.79 | 546.49 | 24,719.37 | 2,256.91 | 145.63 | 2,138.29 |
| CR after, 256 | 4,859.12 | 281.57 | 3,252.67 | 3,160.26 | 443.54 | 10,146.90 | 497.88 | 22,641.94 | 2,403.75 | 159.00 | 2,189.32 |
| CR after, 1024 | 4,577.20 | 252.71 | 3,372.64 | 3,147.38 | 395.03 | 11,774.21 | 492.02 | 24,011.19 | 2,301.00 | 149.93 | 4,499.51 |

The original CR learner exhausted the 5,400 MiB allocator budget during its first forward at minibatch 1024. The 256-row pair holds the game count, seed, network and optimizer minibatch fixed. The 1024-row result measures the shipped optimizer batch with activation recomputation. PyTorch's peak allocated bytes and peak reserved bytes are separate measurements. The resident CUDA process also uses memory outside the allocator.

The shipped magnet activates after a role has completed its first 50 updates. The following diagnostic profiles set only `magnet_warmup = 0` in an isolated profile. These runs exercise the KL, optimizer and magnet update together during the measured rotation.

| Profile / implementation | Env step | H2D | Actor infer | Opponent infer | GAE / pack | Learner step | Other | Total ms | Env steps/s | Updates/h | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LoL before, 8192 | 80.45 | 121.72 | 465.57 | 441.08 | 956.02 | 849.32 | 193.52 | 3,107.68 | 21,088.39 | 1,158.42 | 3,452.38 |
| LoL after, 8192 | 78.77 | 120.74 | 490.06 | 458.94 | 193.70 | 850.55 | 189.87 | 2,382.62 | 27,505.88 | 1,510.94 | 3,483.95 |
| CR before, 256 | 4,765.61 | 341.52 | 3,287.96 | 3,172.34 | 1,413.27 | 13,323.76 | 573.74 | 26,878.20 | 2,043.48 | 133.94 | 2,155.42 |
| CR after, 256 | 4,637.60 | 308.56 | 3,280.64 | 3,264.62 | 451.30 | 12,818.19 | 538.60 | 25,299.52 | 2,174.40 | 142.30 | 2,206.46 |
| CR after, 1024 | 5,239.52 | 238.70 | 3,315.49 | 3,057.48 | 561.12 | 14,661.86 | 570.26 | 27,644.42 | 2,020.88 | 130.23 | 4,528.87 |

## Concurrency

The sweeps time complete mixed-league steps with a CUDA fence at update boundaries. CR plays complete episodes, so changing its game count changes the number of trajectories and the number of optimizer samples. LoL keeps 128 time steps in every candidate, so 768 and 1024 games collect more transitions per update. The overnight profiles select among the candidates with the original rollout and optimizer budgets.

### X-Bow on the 5080

| Games / threads / minibatch | Total ms | Env steps/s | Updates/h | Allocated / reserved MiB | GC ms / update |
|---|---:|---:|---:|---:|---:|
| 64 / 8 / 1024 | 24,282.48 | 2,285.86 | 148.26 | 4,499.5 / 5,390 | 101.7 |
| 64 / 12 / 1024 | 23,532.73 | 2,343.93 | 152.98 | 4,499.5 / 5,320 | 132.3 |
| 64 / 16 / 1024 | 23,939.49 | 2,307.93 | 150.38 | 4,499.5 / 5,390 | 126.3 |
| 96 / 16 / 1536 | OOM in warmup | — | — | 5,222.6 / 5,404 | — |
| 128 / 16 / 2048 | OOM in warmup | — | — | 5,207.6 / 5,396 | — |

CR selected **64 games, 12 threads, minibatch 1024**. The three measured updates recorded JVM GC time of 153, 126, 118 ms. JVM heap use at the measured boundaries ranged from 19.66 to 19.67 MiB. The process used at most 5,424 MiB in samples taken about every 250 ms. Both larger candidates reached the allocator limit during the learner forward. With EMAgnet active, the separate 64/8/1024 rotation peaked at 4,529 MiB allocated and 5,706 MiB sampled process memory. These are short-run stability observations.

### Aatrox on the 5080 and the 5090 projection

| Games / threads / minibatch | Total ms | Env steps/s | Updates/h | Allocated / reserved MiB | 5080 GPU busy / 5090 scenario, env steps/s |
|---|---:|---:|---:|---:|---:|
| 512 / 12 / 8192 | 2,071.97 | 31,629.76 | 1,737.47 | 3,417.1 / 3,734 | 44.5% / 39,435 |
| 512 / 16 / 8192 | 2,054.21 | 31,903.24 | 1,752.50 | 3,417.1 / 3,734 | 48.6% / 40,703 |
| 512 / 20 / 8192 | 2,378.98 | 27,547.96 | 1,513.25 | 3,417.1 / 3,734 | 34.1% / 32,462 |
| 768 / 18 / 12288 | 2,498.56 | 39,344.29 | 1,440.83 | 5,048.6 / 5,508 | 51.7% / 51,083 |
| 1024 / 18 / 16384 | 3,020.47 | 43,394.60 | 1,191.87 | 6,680.2 / 7,294 | 50.1% / 55,825 |

LoL selected **512 games, 16 threads, minibatch 8192** for a budget-preserving 5090 launch. At 512 games the native simulator used 3.7% of detailed update time at 12 threads. The GPU was busy 48.6% of sampled wall time at the selected setting. The host spends substantial time issuing work and preparing data between kernels. The 1024-game batch delivered the most local steps per second and doubled the number of games per update. The 5090 column is an illustrative projection using the supplied 1.8× compute ratio and measured busy fraction `f`, giving `5080 rate / (1 − f + f/1.8)`. Sampling covers the measured rotation at roughly 0.45 s intervals. CPU dispatch, bandwidth and overlapping work limit the accuracy of this estimate. A direct 5090 measurement is pending.

## Reproducing the measurements

From the version root, run the profiler with a fresh evidence directory. Replace the profile with `configs/cr_xbow_league` and add `--allocator-limit-mib 5400` on the 5080. Use `--games`, `--threads`, `--minibatch` and `--wall-only` to repeat a sweep entry. Warmup rows are labeled in the JSONL. The summary excludes them. The output also contains the effective configuration, command, source metadata and working-tree archive. Native sessions and temporary league checkpoints are removed at exit.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/sky/miniconda3/envs/pytorch/bin/python scripts/profile_pipeline.py \
  --config configs/lol_aatrox_league --warmup 1 --updates 3 \
  --output "data/pipeline_checks/lol-$(date +%Y%m%d-%H%M%S%N)"
```

The detailed clock synchronizes CUDA at each phase transition and charges nested calls exclusively. Env covers native stepping and observation packing. H2D covers explicit NumPy-to-CUDA conversion and CR's pinned packet write and transfer. Actor includes the live actor and rollout value critic. Opponent includes roster loading and frozen actor calls. Prepare includes return estimation and learner observation gathering. Learner includes the remaining forward, loss, backward, clipping, optimizer, EMA and diagnostics. Other includes rollout bookkeeping, device-to-host results, role restoration, immutable learner/policy writes and cleanup. The timed interval is one `MixedLeague.step()` and its cleanup. Startup, the outer run journal, deployment publication, plots and periodic evaluations have separate costs.

## Numerical checks

At seed 7301, the actual CUDA Main update on each game matched the archived implementation bit-for-bit on loss, entropy, learner and deployment weights, optimizer, magnet, and both RNG states. The LoL critic also matched. The checks used active EMAgnet, eight games and minibatch 64. LoL loss/entropy were 0.999012969 / 1.995282599 and CR were 0.681259515 / 0.403544546. A second two-game CR update at minibatch 600 exercised attention recomputation and matched at 1.030180513 / 0.525045915. CR CUDA requires deterministic warn-only mode for adaptive pooling backward. The reduced CR model also matched all compared state in a strict deterministic CPU run. [Per-state fingerprints](../data/pipeline_wave4/parity/summary.json)

Fixed-width observations are stacked once per rollout. CR gathers its variable-width event histories in the sampled order and pads them to the selected frames' maximum. Stateless minibatches already contain only active rows. Minibatch diagnostics use one host transfer per update and retain their original weighting and summation order. Large CR batches recompute the attention blocks during backward. Frozen LoL models flatten their cloned LSTM parameters for cuDNN.

CR's graph actor already packs its fields and uniforms into pinned memory and uses one nonblocking transfer. Games assigned to the same snapshot share a forward pass. The bounded GPU weight cache retains up to `active_opponents` immutable policies across role switches. The collector releases CR graph activation pools before learning. The learner keeps the existing fused CUDA AdamW, gradient finite check, BF16 setting and `set_to_none=True`. The FP32 precision setting and cuDNN algorithm selection use the original defaults.

CR at 64/8/1024 measured 2,286 steps/s with its existing graph actor and 1,760 in eager mode. The LoL profile validator rejects rollout CUDA graphs. A full-graph Dynamo capture probe of the live LoL actor stopped at its LSTM. Both host profiles retain their original inference backend. The production launcher completed update 1 and resumed through all three roles to update 4 for both host profiles on the local 5080. The initial checkpoint digest and committed journal sequence matched. The complete regression suite passed all 122 tests in 69.62 s. [Regression log](../data/pipeline_wave4/parity/delivered-suite.log)

## Overnight commands

Run each command from `/home/sky/RL/SPLab/SPLab_V0` on the indicated host. The launcher resolves the `pytorch` environment. For an interrupted run, append `--resume` to the same launch command.

**Local RTX 5080, X-Bow**

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  bash scripts/run.sh run --config configs/hosts/local_5080_cr --allocator-limit-mib 5400 --hours 8
```

**sky-5090, Aatrox**

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  bash scripts/run.sh run --config configs/hosts/sky_5090_lol --hours 8
```

After `bash scripts/sync_5090.sh --uncommitted --build`, verify the 5090 locally on the worker with one command. Its summary supplies the measured worker rate to replace the projection.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/sky/miniconda3/envs/pytorch/bin/python scripts/profile_pipeline.py --config configs/hosts/sky_5090_lol --warmup 1 --updates 3 --output "data/pipeline_checks/5090-$(date +%Y%m%d-%H%M%S%N)"
```
