# Clash Royale M1 Battle

CR uses crforge ladder BattleNet with one policy per public perspective. The model consumes public hand cycle, visible entities, deployment history and per-slot placement masks. It emits WAIT or one of four hand slots. Each legal slot has a conditional 18 × 32 placement grid. The `classic6` profile stratifies over distinct deck pairs from the fixed six-deck pool, and `xbow` mirrors one deck. Use `deck = random` with `pool = full112` or `pool = classic32` to sample independent decks from a pinned pool. Pinned card descriptors and classic deck names are in [the catalogue](../python/splab/games/cr/catalog.py).

SPLab resolves the following environment variables at adapter construction.

| Variable | Default |
| --- | --- |
| `CRFORGE_INSTALL` | `/home/sky/.local/share/crforge/install` |
| `CRFORGE_TABLES` | `/home/sky/.local/share/crforge/tables/16.635.8` |
| `JAVA_HOME` | `/home/sky/.local/share/crforge/jdk`, when installed |

Install the crforge Python bridge in the `pytorch` environment or expose its package on `PYTHONPATH`. `bash scripts/build.sh --cr` builds the version-local observation packer. `SPLAB_CR_PACKER=auto` selects it when available, `native` requires it, and `numpy` uses the equivalent NumPy paths.

Zero-prior policies use learned WAIT and slot logits over the legal commands. The game prior adds a slot probability floor and regularizes timing, conditional card choice and placement. In the X-Bow recipe, cosine schedules take the timing KL and deployment slot floor to zero by update 800. Placement KL reaches zero at update 500. The conditional slot KL anneals from 0.025 to `slot_kl_tail`. Its forward KL from the legal-slot uniform yields a restoring gradient for rarely selected legal cards when two or more cards are legal. BattleNet combines the floor and learned card probabilities in log space to preserve this gradient as probabilities shrink. X-Bow keeps a 0.0015 tail in the training loss. The deployment slot floor is zero from the published u800 checkpoint onward. [X-Bow prior settings](../configs/cr_xbow_emagnet/selfplay.cfg) · [Prior implementation](../python/splab/games/cr/adapter.py)

BattleNet's auxiliary heads predict resource differences, the enemy card cycle, future lane health and crown changes, and future spatial occupancy. The collector records the privileged fields for the current observation while CUDA inference is in flight, before advancing the arena. `LEAGUE_AUX_WEIGHTS` applies the per-head weights and `auxiliary_weight` scales the combined loss. X-Bow uses a combined multiplier of 0.65. [Auxiliary targets and weights](../python/splab/games/cr/targets.py) · [X-Bow training settings](../configs/cr_xbow_emagnet/train.cfg)

`bash scripts/web.sh cr` starts browser play with version-local checkpoints and self-contained replay export. Use `--runs-dir` to browse another SPLab output directory or `--checkpoint` to open directly against a compatible CR policy.
