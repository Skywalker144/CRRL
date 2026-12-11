# Paired evaluation

```bash
bash scripts/run.sh match --config configs/cr_xbow_v4_pfsp \
  data/cr_xbow_v4_pfsp/latest.pt bot:ScriptedBot --pairs 32
bash scripts/run.sh tournament --config configs/cr_xbow_v4_pfsp \
  emagnet=data/cr_xbow_v4_pfsp/latest.pt p2sro=data/cr_xbow_p2sro/latest.pt \
  --cache data/evaluation-cache --output data/tournament.json
CONFIG_DIR=configs/autoexp_example bash scripts/autoelo.sh
```

A pair reuses the native seed, physical-seat decks and per-seat sampling seed. Only the policies exchange seats. The classic6 profile uses 36 openings with one per ordered deck pair. X-Bow uses 32 mirror openings. Both legs contribute to wins, draws and losses. Classic6 reports `matchup_results` keyed by the first entrant's deck and the opponent's deck as `own/opponent`. Each direction gets one game from each physical seat over the 36 openings. Swapping entrant order transposes the matchup keys and exchanges wins and losses. A draw contributes half a point. The evaluation profile supplies the matchup distribution, independently of where each compatible policy trained. Both entrant orders share one cache entry with the appropriate score orientation. The cache key includes checkpoint and bot content, simulator binaries, inference runtime, physical opening plan and sampling temperature.

CR advances both legs in a single native session. Each policy receives its active blue rows followed by its active red rows, drawing from independent physical-seat generators for each leg. BattleNetV4 and all three BattleNetV5 modes can play each other in `match`, tournaments and AutoElo. The session constructs the public view required by each checkpoint from a shared simulator snapshot. Each entrant is checked against its declared model contract, including the V5 feature revision. Frame-LSTM entrants start with zero memory in both legs and advance only their live physical seats. CUDA inference at temperature 1 uses graphs with bounded row and history buckets or fixed recurrent state buffers. Other temperatures use eager inference. A periodic evaluation reuses its native session, left policy and compatible opponent graph across matches, then releases those resources. Cache protocol 8 includes content hashes for the observation and inference code, the resolved packer backend, and the native packer binary when used. A trainer's rollout actors stay resident throughout.

Bradley–Terry Elo fits counts from the paired games and centers the fitted ratings at 1000. Each pair has a symmetric pseudocount prior. Population payoffs are win scores minus 0.5. Symmetric rates are complementary with a 0.5 diagonal. Projected replicator dynamics time-averages simplex iterates with a configured exploration floor. The HiGHS linear program minimizes the highest payoff available to a pure best response. Reports show the maximum exploit and the symmetric duality gap, which must be smaller than `1e-7` for the exact solve.

AutoElo connects nearby snapshots within arms and finds a nearest snapshot in each other arm for every checkpoint. In `eval.cfg`, `match_by = update` is the default. With `match_by = elapsed`, it searches the checkpoints with recorded wall-clock times if the source checkpoint has a time. It uses update numbers when the source or the entire target arm lacks times. Ties favor the earlier update. One Bradley–Terry fit gives the graph a common rating scale. The optional final round robin provides a complete matrix for the population solvers.

The experiment reads only published checkpoints. Under `autoelo/`, `plots/elo.png` shows Elo by update and by training hours when elapsed times are available. With final cross-play, `results.json` includes the final win matrix and `plots/population.png` visualizes it.

## Per-run dashboards

`plots/evaluation.png` tracks fixed-seed bot win rates with conservative 95% intervals using each opening pair as one bounded sample, Global Bradley–Terry Elo, population exploitability and historical checkpoint scores. At each evaluation, the deployed EMA plays up to eight earlier published checkpoints. Selection keeps the earliest checkpoint and the two most recent when the archive exceeds eight, with deterministic geometric strata across the remaining history.

The X-Bow memory experiment compares recipes at equal elapsed time. The arms share the same deck, pool and games per update. Elapsed time includes each recipe's configured sampler concurrency. [Experiment](../configs/exp_cr_xbow_v5_memory/exp.cfg)

`evaluation/elo_history.json` stores paired W/D/L counts and a global fit anchored at 1000 Elo for the earliest checkpoint in the graph. The fit uses played pairs and an L2 penalty on log strengths. The Elo timeline reflects the latest global fit. At each evaluation node, Nash uses observed half-draw scores and fills unplayed pairs with that node's Bradley–Terry probabilities. The maximum disadvantage compares the latest EMA against every opponent in that population. Mean and lowest historical scores use the actual matches from that evaluation. On `--resume`, missing scheduled evaluations are backfilled from available committed snapshots, using the same content-addressed `match-cache/`.

`plots/training.png` shows optimizer, policy, auxiliary and throughput measurements. `plots/tactics.png` shows game-specific outcomes and tactics. CR tracks per-card plays per learning seat, normalized entropy over legal placements, elixir use and paid WAIT exposure. Older metrics files can still render, with unavailable measurements left blank. [Dashboard source](../python/crrl/plotting.py)

`plots/multideck.png` shows classic6 diagnostics. The script panel prefers ScriptedBot and averages each learner deck's score equally over all six opposing decks. The heatmap shows the latest directed matchup scores and their row and column means. Evaluation panels read `matchup_results`. Reports with only the physical-seat `deck_results` field leave those panels waiting for directed data.

The training panels show `deck_score` for completed learning seats and `deck_at_cap` for active learning decisions with at least 9.99 available elixir. Decks without support have gaps. The recognition panel plots Top-8 enemy deck accuracy at 0, 1, 2, 3 and at least 4 revealed cards. Logs with only the coarser reveal buckets display 0–3, 4–7 and 8. [Dashboard source](../python/crrl/plotting.py)

## Mixed league diagnostics

`PROGRESS.md` shows the latest Main measurements and their global update numbers. Periodic evaluation plays the deployed Main against each built-in bot, the initial Main and the most recent distinct historical Main when available. All comparisons use the same opening seeds and both seats. `evaluation/update-*.json` saves W/D/L counts, scores and historical opponent identities.

The PFSP table gives each retained opponent's current EMA score and lifetime finished-game count. The summary averages the EMA scores over opponents with completed games. The league plot reports the raw score for each Main update with completed PFSP games. A draw contributes half a point in both views. Training entropy sums the occupancy-weighted action-head entropies. EMAgnet KL measures the unweighted joint action divergence from the learner to its EMAgnet reference in nats, before the minibatch optimizer step. It becomes available after magnet warmup. Exploiter scores come from paired admission matches at generation boundaries. Pending measurements appear as gaps. [League timeline](../python/crrl/plotting.py)
