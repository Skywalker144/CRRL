# Clash Royale M1 Battle

CR uses crforge ladder BattleNet with one policy per public perspective. The model consumes public hand cycle, visible entities, deployment history and per-slot placement masks. It emits WAIT or one of four hand slots. Each legal slot has a conditional 18 × 32 placement grid. The `classic6` profile stratifies over distinct deck pairs from the fixed six-deck pool, and `xbow` mirrors one deck. Use `deck = random` with `pool = full112` or `pool = classic32` to sample independent decks from a pinned pool. Pinned card descriptors and classic deck names are in [the catalogue](../python/splab/games/cr/catalog.py).

SPLab resolves the following environment variables at adapter construction.

| Variable | Default |
| --- | --- |
| `CRFORGE_INSTALL` | `/home/sky/.local/share/crforge/install` |
| `CRFORGE_TABLES` | `/home/sky/.local/share/crforge/tables/16.635.8` |
| `JAVA_HOME` | `/home/sky/.local/share/crforge/jdk`, when installed |

Install the crforge Python bridge in the `pytorch` environment or expose its package on `PYTHONPATH`. `bash scripts/build.sh --cr` builds the version-local observation packer. `SPLAB_CR_PACKER=auto` selects it when available, `native` requires it, and `numpy` uses the equivalent NumPy paths.

Zero-prior policies use learned WAIT and slot logits over the legal commands. The game default adds a 0.93 WAIT prior, slot floor and weighted command, slot and placement regularizers. Auxiliary targets use the simulator's privileged labels outside actor inputs. This version trains M1 battle policies with fixed deck scenarios.

`bash scripts/web.sh cr` starts browser play with version-local checkpoints and self-contained replay export. Use `--runs-dir` to browse another SPLab output directory or `--checkpoint` to open directly against a compatible CR policy.
