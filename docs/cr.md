# Clash Royale M1 Battle

The actor reads one seat's visible observations and chooses WAIT or one of four native hand slots. Each playable slot has a conditional 18 × 32 placement mask. Horizontal augmentation mirrors both the placement mask and the recorded action. Buildings with even footprints snap to tile boundaries, so the reflection uses each physical seat's placement anchor. The vector runs fixed eight-card decks and level-11 battles. `deck = classic6` stratifies over the 36 ordered deck pairings including mirrors. `deck = xbow` and `deck = pekka-bridge` select fixed mirrors. `deck = random` uses `pool = classic32` or `pool = full112` to draw independent legal eight-card decks. [Catalogue](../python/crrl/games/cr/catalog.py)

| Runtime setting | Default |
| --- | --- |
| `CRFORGE_INSTALL` | `/home/sky/.local/share/crforge/install` |
| `CRFORGE_TABLES` | `/home/sky/.local/share/crforge/tables/16.635.8` |
| `JAVA_HOME` | Installed crforge JDK when present |

Expose the Python bridge on `PYTHONPATH` or install it in `pytorch`. Build the native packer using `bash scripts/build.sh`. Set `CRRL_CR_PACKER=native` to require it, or `numpy` to run the reference packer.

## Public policy

BattleNetV4 has width 256, four attention blocks, eight heads and 3,525,342 trainable parameters with auxiliary heads. Its 123 attention tokens comprise 48 entities, 36 regions, eight own deck cards, up to eight revealed enemy cards, four absolute-time history summaries, eight recent events per side and three readouts. Four raw slots gather their encoded representations from the own deck. Missing refill slots are masked. Revealed enemy cards retain global vocabulary IDs, capped public play gaps and recent shown-play ranks. The 17 game scalars are independent of pool size. Pending own placements travel with integer card IDs and their geometry. [Public packing](../python/crrl/games/cr/arena.py) · [Network](../python/crrl/games/cr/architectures.py)

The full audit supplies common card and entity descriptors. Checkpoints identify the observation schema, vocab, static tables, action mask and network contract separately from each run's deck pool, deal protocol and training configuration. Compatible weights can initialize a fresh run or play any pool. Resume restores the original run from its committed journal. [Model inputs](../python/crrl/games/cr/adapter.py) · [Verification](../python/crrl/core/trainer.py)

## Learner supervision

The auxiliary register produces card-indexed membership and conditional cycle logits over the audited cards. The active pool defines the unknown membership candidates. Known membership receives an exact probability from public reveals and the eight-card constraint. At eight candidates membership loss is zero. Cycle CE uses only true deck cards with a valid hand or first-four queue label. Hand Top-4 uses the product of membership probability and conditional hand probability. Reveal-binned scores use explicit supports. The spatial head classifies live deployed entities as buildings, flying or ground troops on each side. [Targets and coefficients](../python/crrl/games/cr/targets.py)

The actor consumes only public fields. Optional counterfactual command values use private training data and detached public command tokens on the learner. Each iteration resets a complete batch of episodes and shuffles live learner rows for optimization. CUDA graphs capture actor forwards by row and history bucket. [Collection](../python/crrl/core/trainer.py) · [Actor](../python/crrl/games/cr/actor.py)

The PFSP launch profiles apply an expected WAIT cost of 0.0004 per second after one continuous second of being able to play at 9.99 or more available elixir. A play or loss of eligibility resets the timer. The policy penalty leaves rewards and value targets unchanged. [Session and exposure](../python/crrl/games/cr/parallel.py) · [Regularizers](../python/crrl/core/regularizers.py)

`bash scripts/web.sh --device cpu` starts browser play with self-contained replay export. Use `--runs-dir` to select a run tree or `--checkpoint` to open directly against a compatible policy. When the opponent's card pool covers the six classic decks, either player can use a chosen deck or a seeded random classic deck. The setup panel applies both choices on restart. Browser clients keep an HTTP/1.1 connection and request `/api/state?game=<game_id>&since=<revision>` to wait for a change. New game IDs include card metadata and opponent choices. An idle wait returns JSON `null` after 15 seconds.
