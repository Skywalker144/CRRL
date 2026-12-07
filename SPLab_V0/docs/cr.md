# Clash Royale M1 Battle

CR uses one policy per public perspective in crforge ladder battles. The model consumes public hand cycle, visible entities, deployment history and per-slot placement masks. It emits WAIT or one of four hand slots. Each legal slot has a conditional 18 × 32 placement grid. The `classic6` profile stratifies over distinct deck pairs from the fixed six-deck pool, and `xbow` mirrors one deck. Use `deck = random` with `pool = full112` or `pool = classic32` to sample independent decks from a pinned pool. Pinned card descriptors and classic deck names are in [the catalogue](../python/splab/games/cr/catalog.py).

SPLab resolves the following environment variables at adapter construction.

| Variable | Default |
| --- | --- |
| `CRFORGE_INSTALL` | `/home/sky/.local/share/crforge/install` |
| `CRFORGE_TABLES` | `/home/sky/.local/share/crforge/tables/16.635.8` |
| `JAVA_HOME` | `/home/sky/.local/share/crforge/jdk`, when installed |

Install the crforge Python bridge in the `pytorch` environment or expose its package on `PYTHONPATH`. `bash scripts/build.sh --cr` builds the version-local observation packer. `SPLAB_CR_PACKER=auto` selects it when available, `native` requires it, and `numpy` uses the equivalent NumPy paths.

Zero-prior policies use learned WAIT and slot logits over the legal commands. The game prior adds a slot probability floor and regularizes timing, conditional card choice and placement. In the X-Bow recipe, cosine schedules take the timing KL and deployment slot floor to zero by update 800. Placement KL reaches zero at update 500. The conditional slot KL anneals from 0.025 to `slot_kl_tail`. Its forward KL from the legal-slot uniform yields a restoring gradient for rarely selected legal cards when two or more cards are legal. BattleNet combines the floor and learned card probabilities in log space to preserve this gradient as probabilities shrink. X-Bow keeps a 0.0015 tail in the training loss. The deployment slot floor is zero from the published u800 checkpoint onward. [X-Bow prior settings](../configs/cr_xbow_emagnet/selfplay.cfg) · [Prior implementation](../python/splab/games/cr/adapter.py)

The auxiliary heads predict resource differences, the enemy card cycle, future lane health and crown changes, and future spatial occupancy. The collector records the privileged fields for the current observation while CUDA inference is in flight, before advancing the arena. `LEAGUE_AUX_WEIGHTS` applies the per-head weights and `auxiliary_weight` scales the combined loss. X-Bow uses a combined multiplier of 0.65. [Auxiliary targets and weights](../python/splab/games/cr/targets.py) · [X-Bow training settings](../configs/cr_xbow_emagnet/train.cfg)

## Network architectures

| `network.arch` | Board and context encoder |
| --- | --- |
| `battlenet` (default) | Entity and region attention with a full-resolution dilated decoder |
| `battlenet_v2` | Attention over up to 32 entities and public context, with a two-scale dense spatial decoder |
| `battlenet_v3` | Matched-capacity 2D-RoPE entity attention with count-normalized sum, max and log-count grid, 64-channel dense NBT U-Net, bounded FiLM and weak-coupled placement |
| `battlenet_v4` | Stateless attention over regions, entities and public history, with a full-resolution dilated decoder and separate policy, value and auxiliary tokens |
| `kata_hybrid` | Sum/max entity grid, dense stem and 144 patch tokens with 16 inline context tokens |
| `kata_nbt_conv` | Sum/max entity grid, multiscale nested convolutional bottlenecks, global mean/max pooling and FiLM |

V2, V3 and the Kata variants share a 32-channel event encoder with four buckets by play order and the last ten deployments per seat. Their placement head applies per-card FiLM to shared board features. Each card's command score includes a weighted log-mean-exp over its legal placement logits, with weight 0.25 in V3 and 1.0 in the other variants. The game prior supplies the separate WAIT gate when enabled. The alternatives process the public hand in card-ID order and return outputs to the original slots. [Architecture implementation](../python/splab/games/cr/architectures.py)

V4 reads the same public observation as the other architectures. Its context includes the complete own deck, both public queues, eight recent event tokens per seat and four absolute-time history buckets. The board encoder scatters pending own deployments and combines entity sums, maxima, and friendly and enemy counts. A packed target at `(0, 0)` supplies no target displacement. The X-Bow profile uses four width-256, eight-head attention blocks with 512-wide feed-forward layers. Policy, value and auxiliary tokens have separate readout MLPs. The full-resolution decoder has 32 channels, and the 32-channel bilinear placement scores receive a rank-8 card-conditioned residual. WAIT and slot choice pool the shared board over legal locations using uniform and detached placement weights. The weights select locations while command gradients flow through the shared board. [V4 source](../python/splab/games/cr/architectures.py)

The X-Bow architecture profiles pair checkpoints by elapsed training time. The V4 long profile runs matched 3.5M and 1.0M V4 eight-hour arms when its two completed baseline runs are present as independent copies. From the version root, verify the copies and cache before launching. [Short profile](../configs/exp_cr_arch/) · [V3 long profile](../configs/exp_cr_v3_long/) · [V4 long profile](../configs/exp_cr_v4_long/) · [Paired evaluation](evaluation.md)

```bash
PYTHONPATH=python conda run -n pytorch python -B configs/exp_cr_v4_long/preflight.py
bash scripts/autoexp.sh --config configs/exp_cr_v4_long --dry-run
```

`bash scripts/web.sh cr` starts browser play with version-local checkpoints and self-contained replay export. Use `--runs-dir` to browse another SPLab output directory or `--checkpoint` to open directly against a compatible CR policy.
