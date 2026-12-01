# Self-play algorithms

The actor stores the sampled action and one old log probability per active head. Joint log probability is their sum. Invalid categorical outcomes carry zero probability. Inactive heads take a single dummy outcome at index zero. A direction-dependent LoL distance head integrates direction with the source policy's conditional probabilities.

## Surrogate and regularization

- PPO minimizes the negative clipped importance-weighted advantage. RIPO substitutes `min(epsilon_max, sqrt(delta / max(p_old, 1e-8)))` for the fixed clip radius. Factored RIPO applies that formula to each sampled active head and sums the contributions. Clip rates cover all sampled decisions and distinguish idle/movement from active decisions.
- NeuRD centers each legal logit row and suppresses a sampled contribution at a saturation threshold if its advantage would push it further out. Its detached importance weight uses a configurable cap.
- Uniform magnet uses KL to legal categorical uniforms with optional decay and damping by the last measured anchor KL. EMA magnets blend model parameters at the selected optimizer-step or update cadence. Windows use one lagged snapshot. Reverse KL uses current policy probabilities for conditional weighting. Forward KL uses reference probabilities.
- Arithmetic mixture KL uses the reference posterior within each command. The exact path forms the conditional joint across the sub-heads so it preserves dependence between mixture components. The marginal-head path agrees for a single active sub-head. With two simultaneous sub-heads its error can have either sign.
- R-NaD refreshes a frozen reference at stage boundaries using parameter interpolation. Its KL mode adds reverse KL to the loss. Its reward mode adds the negative sampled log-ratio difference between seats to the policy advantage with a separate dense return.
- The entropy floor rewards entropy. The barrier uses a squared hinge on the mean conditional entropy and weights it by detached branch occupancy. Branch weights are held fixed for the entropy gradient. Game priors enter through each adapter.

The shared return code uses time-major TD(λ) targets in win-probability space and terminates bootstrapping at episode boundaries. The CR shaping return has a separate value readout. LoL BPTT windows stay within episode boundaries. The learner and each frozen reference rehydrate its own state from the episode prefix at the start of each window. CR uses shuffled stateless minibatches across epochs and can capture actor inference with CUDA Graphs.

## Opponent scheduling

Self-play uses both current-policy seats. Uniform FSP samples historical snapshots. Stratified PFSP rotates a bounded resident pool from the full disk archive. Each stratum contributes a snapshot and priorities use `(1 - w)^p + epsilon` with smoothed observed scores. Generational league alternates Main, Main-Exploiter and League-Exploiter. Frozen exploiter candidates enter the archive when their paired score against the designated opponents meets the configured admission threshold.

Pipeline PSRO uses one resident learner and update slices across oracle levels. Each level beyond the first augments the frozen matrix with snapshots of lower active levels. Projected replicator dynamics supplies opponent weights. The first level is measured against the frozen mixture at slice boundaries and at its update cap. The best measured policy is admitted when the cap, performance threshold or stability criterion is reached. Pending artifacts become visible through an atomic training journal. A checkpoint or evaluation interrupted before journal publication can be recomputed from the previous commit.

See [evaluation](evaluation.md) for payoff and meta-strategy conventions.
