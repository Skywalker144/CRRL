# CRRL

CRRL trains and evaluates Clash Royale policies in two-player, zero-sum crforge Ladder battles. BattleNetV4 and BattleNetV5 support fixed mirrors, the six classic decks, and random decks from the 32- or 112-card pool. V5 offers stateless event pooling, an event LSTM, or recurrent frame memory and uses a training-only privileged value network.

## Start here

Run from the repository root. The launcher uses the `pytorch` Conda environment. The simulator needs the installed crforge bridge, JDK, and pinned game tables.

```bash
bash scripts/build.sh
bash scripts/run.sh check-config --config configs/cr_classic6_v4_pfsp
bash scripts/run.sh --config configs/cr_classic6_v4_pfsp --updates 2 --dry-run
bash scripts/run.sh --config configs/cr_classic6_v4_pfsp
bash scripts/run.sh --config configs/cr_xbow_v4_pfsp
bash scripts/run.sh --config configs/cr_xbow_v5_stateless
bash scripts/run.sh --config configs/cr_xbow_v5_event_lstm
bash scripts/run.sh --config configs/cr_xbow_v5_frame_lstm
bash scripts/run.sh check-config --config configs/exp_cr_xbow_v5_memory
```

The launch profiles have open-ended budgets. Add `--updates` or `--hours` for a bounded run and append `--resume` to continue a committed run. Profiles under `configs/` write to the matching path under root `data/`. Use an explicit new output folder and `--weights` to initialize training from a compatible policy.

```bash
bash scripts/run.sh match --config configs/cr_classic6_v4_pfsp \
  data/cr_classic6_v4_pfsp/latest.pt bot:ScriptedBot
bash scripts/run.sh match --config configs/cr_xbow_v4_pfsp \
  bot:HeuristicBot data/cr_xbow_v4_pfsp/latest.pt --pairs 32
bash scripts/web.sh --device cpu
PYTHONPATH=python OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 conda run -n pytorch python -m pytest -q
```

The full suite uses the native simulator and CUDA. For a CPU-only subset, select `-m 'not gpu'`.

| Task | Documentation | Source |
| --- | --- | --- |
| Configure a run or compare experiment arms | [Configuration](docs/configuration.md) | [Profiles](python/crrl/profiles.py), [scheduler](python/crrl/experiment.py) |
| Inspect training objectives, magnets or leagues | [Algorithms](docs/algorithms.md) | [Trainer](python/crrl/core/trainer.py), [core package](python/crrl/core/) |
| Change decks, observations, model or browser play | [CR](docs/cr.md) | [Simulator adapter](python/crrl/games/cr/), [browser](web/cr/) |
| Run paired matches or compare snapshots | [Evaluation](docs/evaluation.md) | [Matches](python/crrl/evaluation.py), [AutoElo](python/crrl/autoelo.py) |
| Measure local training performance | [Pipeline profiling](docs/pipeline_tuning.md) | [Profiler](scripts/profile_pipeline.py) |
