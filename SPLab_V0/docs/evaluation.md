# Paired evaluation

```bash
bash scripts/run.sh match --config configs/lol_aatrox_ripo \
  data/lol_aatrox_ripo/latest.pt bot:Random --pairs 8
bash scripts/run.sh tournament --config configs/lol_aatrox_ripo \
  ppo=data/lol_aatrox_ppo/latest.pt ripo=data/lol_aatrox_ripo/latest.pt \
  --cache data/evaluation-cache --output data/tournament.json
CONFIG_DIR=configs/autoexp_example bash scripts/autoelo.sh
```

A pair reuses the native opening seed and switches policy seats. Both legs contribute to wins, draws and losses. A draw contributes half a point. Tournaments require compatible simulator rules and can compare different model architectures. The cache key includes checkpoint content, simulator identity, device, precision, seed, pair count and sampling temperature.

Bradley–Terry Elo fits counts from the paired games and centers the fitted ratings at 1000. Each pair has a symmetric pseudocount prior. Population payoffs are win scores minus 0.5. Symmetric rates are complementary with a 0.5 diagonal. Projected replicator dynamics time-averages simplex iterates with a configured exploration floor. The HiGHS linear program minimizes the highest payoff available to a pure best response. Reports show the maximum exploit and the symmetric duality gap, which must be smaller than `1e-7` for the exact solve.

AutoElo connects nearby snapshots within arms and snapshots at similar update numbers across arms. It fits one rating scale across that graph. The optional final round robin provides a complete matrix for the population solvers. Results and graphs appear under `autoelo/` next to `PROGRESS.md` and `REPORT.md`. The experiment's matches read only published checkpoints.
