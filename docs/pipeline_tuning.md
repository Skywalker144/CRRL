# Profiling CR training

The profiler uses the normal CR rollout, learner, and checkpoint path. Use a dedicated output directory for each measurement and keep the seed, profile and compute budget consistent across runs.

```bash
PYTHONPATH=python OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  conda run -n pytorch python scripts/profile_pipeline.py \
  --config configs/cr_classic6_v4_pfsp --warmup 1 --updates 3 \
  --output /tmp/crrl-classic6-profile
```

Use `--wall-only` to measure throughput without phase-by-phase CUDA fences. The detailed mode attributes native vector stepping, observation packing, pinned transfers, actor and frozen forwards, learner forwards, and optimization. Choose explicit overrides with `--games`, `--threads` and `--minibatch`. Check peak allocated memory as well as reserved memory, and select `--allocator-limit-mib` only for a deliberately constrained comparison. Profile the effective 5090 or 5080 configuration on the intended host.

Metrics, temporary run state and provenance go to the requested output directory. Warmup rows are excluded from throughput summaries. With KL early stopping enabled, compare the recorded `sgd_steps`, `sample_ms` and `train_ms` alongside wall time. Different numbers of completed optimizer steps can dominate a short thread sweep. For an ongoing experiment, time the same committed update from separate copies of its run directory. [Profiler](../scripts/profile_pipeline.py)
