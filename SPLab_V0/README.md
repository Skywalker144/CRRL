# SPLab V0

SPLab runs two-player, zero-sum self-play experiments for LoL 1v1 and Clash Royale M1 Battle. Both games use the same profile format, policy objectives, magnet implementations, league schedulers and evaluation commands. The LoL and CR simulator dependencies load independently.

## Start here

Run these commands from this version directory.

```bash
CONFIG_DIR=configs/lol_aatrox_ripo bash scripts/run.sh check-config
CONFIG_DIR=configs/cr_xbow_ripo bash scripts/run.sh --updates 10 --dry-run
CONFIG_DIR=configs/autoexp_example bash scripts/autoexp.sh --dry-run
```

Build the simulator you need with `bash scripts/build.sh --lol` or `bash scripts/build.sh --cr`. LoL requires the C++ extension. CR requires an installed crforge Python bridge, Java runtime and pinned card tables. The CR C++ packer accelerates observation packing.

```bash
bash scripts/run.sh run --config configs/lol_aatrox_ripo --updates 500
bash scripts/run.sh run --config configs/lol_aatrox_ripo --updates 750 --resume
bash scripts/run.sh plot --run-dir data/lol_aatrox_ripo
bash scripts/web.sh lol --device cpu
bash scripts/web.sh cr --device cpu
```

## Task routing

| Task | Documentation | Source |
| --- | --- | --- |
| Compose a profile, share initialization or resume an experiment | [Configuration](docs/configuration.md) | [Profiles](python/splab/profiles.py), [scheduler](python/splab/experiment.py) |
| Inspect objectives, KL, exploration or PSRO | [Algorithms](docs/algorithms.md) | [Core](python/splab/core/) |
| Play paired matches or compare experiment arms | [Evaluation](docs/evaluation.md) | [Match and tournament](python/splab/evaluation.py), [AutoElo](python/splab/autoelo.py) |
| Change LoL engine rules, roster or workbench | [LoL](docs/lol.md) | [Arena](cpp/lol_arena/), [specs](spec/), [adapter](python/splab/games/lol/) |
| Change CR decks, runtime or browser play | [CR](docs/cr.md) | [Adapter](python/splab/games/cr/), [browser](web/cr/) |

## Verification

```bash
export PYTHONPATH="$PWD/python"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/sky/miniconda3/envs/pytorch/bin/python -m pytest -q \
  tests/test_profiles.py tests/test_core_math.py tests/test_p2sro_core.py
bash scripts/build.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/sky/miniconda3/envs/pytorch/bin/python -m pytest -q \
  tests/test_lol_integration.py tests/test_cr_integration.py
```

The integration tests require an available CUDA device and their respective native runtimes. Pytest markers `native_lol`, `native_cr` and `gpu` allow independent selection.
