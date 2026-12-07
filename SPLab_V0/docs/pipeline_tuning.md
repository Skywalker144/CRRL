# CUDA training pipeline

## EMAgnet PFSP profiles

`configs/cr_xbow_emagnet` runs 64 games, two epochs and a minibatch of 512. `configs/lol_aatrox_emagnet` runs 512 games, one epoch and a minibatch of 8192. Both profiles use the production PFSP scheduler. The profiler can set `magnet_warmup = 0` in the measured configuration so the first measured update exercises the EMA reference immediately. The resolved configuration, run journal, per-update measurements and source archive are saved alongside the summary.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/sky/miniconda3/envs/pytorch/bin/python scripts/profile_pipeline.py \
  --config configs/cr_xbow_emagnet --allocator-limit-mib 5400 \
  --magnet-warmup 0 --warmup 1 --updates 3 --no-evaluation --wall-only \
  --output "data/pipeline_checks/cr-emagnet-$(date +%Y%m%d-%H%M%S%N)"
```

Use `configs/lol_aatrox_emagnet` without the allocator override for LoL. Omit `--wall-only` for synchronized subphases covering native environment work, data transfer, actor and opponent inference, packing, recurrent prefixes, frozen forwards and learner forwards. Phase fences perturb overlap, so use wall-only runs for throughput and subphase runs for attribution. PFSP wall time includes checkpoint and policy I/O between measured updates. With `--no-evaluation`, it measures the interval between scheduled evaluations. Each game transition counts once. Peak allocated MiB is the largest live allocation during a measured update. Reserved MiB includes unused blocks held by PyTorch's allocator.

The CR collector keeps one Java vector arena per trainer. Each complete rollout resets the arena, seeds, deck plan, orientations, histories and auxiliary labels using the same seeded draw as a fresh session. The arena is reusable scratch state. The next rollout still derives from the checkpointed RNG and matchmaking state. Sampling stages the action, score estimates and log probabilities in pinned buffers and waits for them together before stepping. CR records privileged targets while inference is in flight, and skips shaping potentials and return targets when the scheduled weight is zero.

The CR graph actor pads the seat and event dimensions in its pinned input packet. It repeats the last real observation for unused seats and draws uniforms only for real seats. The profiler's `cr_vector_step_ms` measures wall time inside `VectorBattle.step()`, including the Java battle update and its output buffers. This time is part of sampling and is already included in total update time.

CR packs variable-width event history once per rollout and preserves the original maximum history width for each minibatch. During multi-epoch CUDA learning, the first shuffled epoch fills a bounded FP32 host cache for the pre-update policy and frozen reference logits. Later epochs gather those rows in their own shuffled order. The cache retains the log probabilities at their original precision, reuses the legality masks derived from the current observation and restores CR's deterministic WAIT placement row on device. The host cache is capped at 3 GiB and exists only for the current update. Step-cadence EMAgnet still evaluates its evolving reference at every optimizer step.

LoL gathers valid recurrent prefix rows once per minibatch. The current, old and magnet policies each rebuild their own hidden state using that packed input and the same episode boundaries. Training gathers active learner positions by their integer row coordinates, in the same time-major order as the boolean mask. The post-update stream refresh packs only live episode prefixes before transfer.

The Aatrox collector requests its four entity slots directly from the C++ batch. Full-roster batches use the full entity width. CUDA input fields are queued on the consuming stream. Recurrent rollouts can reuse BF16 weight casts until collection ends, before the next optimizer step.

The optional `configs/cr_xbow_emagnet_compact` profile trims the common empty tail of each X-Bow learner minibatch before transfer. It keeps the positions of live entities, including those beyond the attention limit that contribute to the spatial grid. The remaining entity width is rounded up to a multiple of eight. Rollout and deployment retain their usual input shape. The learning objective and masks are the same. A different tensor width can change BF16 rounding and subsequent sampled games. [Profile setting](../configs/cr_xbow_emagnet_compact/train.cfg) · [Fixed-observation BF16 probe](../data/perf_5090_dec03/entity-probe.json)

### Training and inference precision

The game training profiles inherit `precision.bf16 = true`. The CUDA learner, rollout actor and evaluator use BF16 autocast for eligible network operations. Parameters and AdamW moments use FP32. Action log probabilities, importance ratios and conditional KL use FP32. Return targets are stored in FP32, with FP64 log-ratio arithmetic for V-trace. CPU model execution uses the ordinary FP32 path. CR stores some observation scalars in FP16 before the network reads them. [Precision defaults](../configs/baseline_ppo/train.cfg) · [Action distributions](../python/splab/core/action_space.py) · [Returns](../python/splab/core/returns.py)

Use `--no-bf16` on the profiler to measure a CUDA run with autocast disabled. FP32 kernels follow the runtime's matmul and cuDNN TF32 settings. Compare the same update numbers, temperatures, rollout sizes, optimizer minibatches and evaluation schedule. Report environment steps per wall second and training updates per hour separately when episode lengths vary. Playing strength at a fixed training budget requires paired games on held-out seeds.

### Wall-clock throughput on the RTX 5090

These PFSP measurements use seed 7301, active EMAgnet and the original production rollout and minibatch sizes. They include the run journal and checkpoint I/O and exclude periodic evaluation. The environment-step rates below are total transitions divided by total wall time after one warmup update.

| Game | BF16 reference steps/s | BF16 optimized steps/s | Reference / optimized seconds per update | Measured updates |
| --- | ---: | ---: | ---: | ---: |
| LoL Aatrox | 26,911 | 28,205–28,827 | 2.44 / 2.27–2.32 | 5 per run |
| CR X-Bow, standard | 2,039 | 2,058 | 28.88 / 27.77 | 3 |
| CR X-Bow, compact learner | 2,039 | 2,194–2,226 | 28.88 / 26.20–26.42 | 3 per run |

Ranges show two optimized runs compared with one reference run. CR plays complete episodes. Its ordinary CUDA runs can visit different trajectories and take different numbers of SGD steps even with the same seed. The one-percent change in the standard CR profile is within the variation in these short measurements. The compact learner measured 7.6–9.2% more steps/s than the reference and used 3,892–3,899 MiB peak allocated memory versus 4,250 MiB. [LoL reference](../data/perf_5090_dec03/lol-before/summary.json) · [LoL runs 1](../data/perf_5090_dec03/lol-cast-cache/summary.json) and [2](../data/perf_5090_dec03/lol-delivered/summary.json) · [CR reference](../data/perf_5090_dec03/cr-before/summary.json) · [CR standard](../data/perf_5090_dec03/cr-after/summary.json) · [CR compact runs 1](../data/perf_5090_dec03/cr-compact/summary.json) and [2](../data/perf_5090_dec03/cr-delivered/summary.json)

For 512 Aatrox games, gathering public and private observations from the C++ simulator took 0.083 ms versus 0.334 ms when gathering all slots and copying the first four in Python. In standard X-Bow training the entire CR vector step, including output buffers, took 3.29 s of 27.77 s per update. Doubling its speed with every other phase held fixed would increase end-to-end throughput by about 6.3%. [LoL packing timings](../data/perf_5090_dec03/lol-obs-packing.json) · [CR phase timings](../data/perf_5090_dec03/cr-after/summary.json)

With CUDA deterministic warn-only mode, the full-size eight-thread CR comparison produced identical learner, deployment, optimizer, magnet and RNG state after three updates. It measured 1,232 versus 1,219 steps/s over the last two updates. The ordinary LoL run matched every update's loss, learner decision count and SGD step count over six updates. Its maximum absolute learner-weight difference was 1.20e-7. [State and metric comparison](../data/perf_5090_dec03/training-parity.json) · [CR matched reference](../data/perf_5090_dec03/cr-matched-old/summary.json) · [CR matched optimized](../data/perf_5090_dec03/cr-matched-new/summary.json)

Over updates two and three, BF16 versus disabled autocast measured 30,397 versus 25,579 steps/s for LoL, and 2,060 versus 1,363 for CR. LoL's rollout alone was faster with autocast disabled. Its BF16 learner saved more time than the rollout added. The runtime used the highest FP32 matmul setting and allowed cuDNN TF32. [LoL BF16 updates](../data/perf_5090_dec03/lol-cast-cache/metrics.jsonl) · [LoL FP32 updates](../data/perf_5090_dec03/lol-fp32/metrics.jsonl) · [CR BF16 updates](../data/perf_5090_dec03/cr-after/metrics.jsonl) · [CR FP32 updates](../data/perf_5090_dec03/cr-fp32/metrics.jsonl)

At fixed weights, the two precision modes chose the same highest-probability command on 3,281 of 3,284 LoL seat observations and all 3,169 CR seat observations with more than one legal command. Both networks saw the same history. The mean absolute difference in predicted win probability was 0.035 percentage points for LoL and 0.038 for CR. These early checkpoints came from updates six and four respectively. The CR policy's top command was always WAIT on this sample. When conditioned on the card actually played, the two precisions ranked the same placement cell first on 349 of 393 plays (88.8%). LoL's conditional action choices matched on all 1,262 applicable sampled commands. Equal-time playing strength remains unmeasured. [LoL inference comparison](../data/perf_5090_dec03/lol-full-inference.json) · [CR inference comparison](../data/perf_5090_dec03/cr-full-inference.json)

### Wall-clock throughput on the RTX 5080

The reference and current runs use the same original learning batches, seed and active EMAgnet settings. Each excludes the first update and measures three CR updates or four LoL updates. CR runs with the 5,400 MiB allocator limit. Update rates include the ordinary PFSP journal and checkpoint writes. CR plays complete episodes, so episode lengths affect the number of steps in each update. [Wall-clock comparison and source evidence](../data/pipeline_emagnet_5080/wall-comparison.json)

| Profile | Sample ms | Train ms | Total ms | Env steps/s | Updates/h | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CR reference | 11,691 | 41,985 | 53,808 | 1,100 | 66.90 | 4,248 / 5,012 |
| CR current | 11,164 | 33,049 | 44,364 | 1,294 | 81.15 | 4,249 / 5,084 |
| LoL reference | 975 | 2,125 | 3,195 | 20,511 | 1,126.70 | 3,830 / 4,244 |
| LoL current | 973 | 1,952 | 3,020 | 21,704 | 1,192.22 | 3,841 / 4,242 |

### Synchronized phases on the RTX 5080

These diagnostic runs use seed 7301, BF16, active EMAgnet, two OpenMP and MKL threads, and a 5,400 MiB CUDA allocator limit for CR. The effective simulator thread counts are eight for CR and sixteen for LoL. The table excludes the warmup update and averages the next two CR updates and four LoL updates. Native environment time includes reset, stepping and observation packing. The CR reference also records auxiliary labels during observation. The current collector records those labels under other sampling work. Packing covers the separately instrumented row and target hooks.

| Profile | Env ms | Actor + opponent ms | H2D ms | Packing ms | Recurrent prefixes ms | Frozen forwards ms | Learner forward ms | Sample ms | Train ms | Total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CR reference | 5,163 | 6,451 | 403 | 849 | — | 16,429 | 8,220 | 12,301 | 42,944 | 55,391 |
| CR current | 5,033 | 6,238 | 386 | 447 | — | 8,091 | 8,192 | 12,267 | 35,171 | 47,577 |
| LoL reference | 93 | 745 | 177 | 246 | 736 | 271 | 138 | 1,044 | 2,129 | 3,274 |
| LoL current | 79 | 745 | 152 | 118 | 724 | 271 | 137 | 1,030 | 1,971 | 3,111 |

The synchronized runs retain per-update measurements and the effective profiles. [Detailed CR reference](../data/pipeline_emagnet_5080/detail-before-cr/summary.json) · [Detailed CR current](../data/pipeline_emagnet_5080/detail-after-cr/summary.json) · [Detailed LoL reference](../data/pipeline_emagnet_5080/detail-before-lol/summary.json) · [Detailed LoL current](../data/pipeline_emagnet_5080/detail-after-lol/summary.json)

### CUDA numerical checks

The five full-size LoL updates at seed 7301 retained identical learner decisions, SGD counts and RNG states. The maximum learner weight difference was `1.49e-8`. The largest critic weight difference was `3.73e-9`. [LoL checkpoint comparison](../data/pipeline_emagnet_5080/lol-full-parity.json)

The seeded CR check uses six games, minibatch 128, two epochs and active EMAgnet. It compares the same initialization and seed with deterministic warn-only mode. Adaptive pooling and memory-efficient attention emit warnings for CUDA backward. The first update produced 11,475 learner decisions and 180 SGD steps in both runs. Loss differed by `5.43e-7`, anchor KL by `8.36e-7`, and the final learner weights by `1.77e-6` RMS with a maximum of `1.97e-4`. Bypassing the replay cache matched the reference checkpoint bit-for-bit. [CR first update comparison](../data/pipeline_emagnet_5080/validation/cr-first-update.json) · [Cache ablation](../data/pipeline_emagnet_5080/validation/cr-without-cache.json)

The cache audit compares the same rows against fresh frozen forwards in twelve second-epoch minibatches. Legal supports and command logs matched exactly. Position log probabilities differed by at most `5.04e-4` with a mean absolute difference of `8.48e-7`. The maximum absolute difference in minibatch mean KL was `2.21e-10`. First- and second-epoch shuffles can give the same row different BF16 forward shapes. The replay storage itself retains FP32. [CR cached distribution audit](../data/pipeline_emagnet_5080/validation/cr-after/cache-audit.jsonl)

In the reduced CR check, two uninterrupted updates and two updates split across fresh processes produced identical checkpoint state. The current code also resumed a checkpoint produced by the reference implementation. LoL resumed one reference checkpoint with each implementation. Learner, critic, policy, magnet and RNG states matched exactly, with optimizer differences below `1e-10`. Across processes, LoL restores training and RNG state and starts fresh simulator episodes. The validation processes checked simulator import isolation, and the complete suite passed 175 tests. [CR continuation](../data/pipeline_emagnet_5080/validation/cr-resume.json) · [LoL resume comparison](../data/pipeline_emagnet_5080/validation/lol-resume.json) · [Pytest log](../data/pipeline_emagnet_5080/pytest.log)

### Larger minibatches on the RTX 5080

These allocator checks each exercise one cold update with active EMAgnet and the default game count. Both candidates ran out of memory under the 5,400 MiB cap and completed with the full device allocator budget. Changing the optimizer minibatch also changes the SGD schedule, so the figures describe capacity and short-run performance for separate profiles.

| Profile / candidate minibatch | Uncapped update ms | Uncapped peak allocated / reserved MiB |
| --- | ---: | ---: |
| CR / 1024 | 50,726 | 4,617 / 5,560 |
| LoL / 16384 | 3,276 | 7,522 / 9,126 |

Each profile retains its original minibatch. [CR capped](../data/pipeline_emagnet_5080/cr-large-cap/failure.json) · [CR full budget](../data/pipeline_emagnet_5080/cr-large-full/summary.json) · [LoL capped](../data/pipeline_emagnet_5080/lol-large-cap/failure.json) · [LoL full budget](../data/pipeline_emagnet_5080/lol-large-full/summary.json)

## Mixed-league host profiles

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

`magnet_warmup` counts completed updates per learner role. The diagnostic profiles below use `magnet_warmup = 0` to exercise the KL, optimizer and magnet update together during the measured rotation.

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
