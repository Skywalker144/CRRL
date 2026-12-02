# LoL 1v1

The native C++17 arena supports the [13-champion roster](../spec/ROSTER13.md). Rules and champion attributes are in [the mechanics contract](../spec/MECHANICS.md) and the [champion specs](../spec/champions/). The environment setting `champions` selects the training roster by ID or with `all`. Use `bash scripts/build.sh --lol` to install the version-local `_arena` extension.

The actor encodes visible entities, then uses a residual LSTM for belief state. The auxiliary heads predict health differences and privileged enemy position, velocity and cast labels. The optional privileged critic has its own encoder and recurrent state. Commands use the arena's legal mask. Direction uses a per-command 32-way head and distance uses a five-way head conditioned on command and direction. Disabled branches use the native zero index. Setting `prior_mode = none` removes the directional aim-bias parameter. The game default initializes the directional prior at 1.1 toward the opponent.

## Aatrox bush vision

Set `enable_bushes = true` in the Aatrox mirror profile's `[environment]` section. The default is false. The two circular bushes sit at opposite sides of the arena. Both seats share the same rules and action space. At the standard radius of 1,000 units, each bush has radius 190 and its center is 520 units from the lane center. [Native geometry](../cpp/lol_arena/arena.hpp)

An opponent in a bush becomes visible when the observer enters that bush, when their centers are within the sum of their base body radii (130 units for Aatrox), or for 1.5 seconds after the opponent starts a basic attack, Q or W from a bush. Losing vision breaks a targeted attack windup and chase lock. Q and W still collide with concealed targets. E, Flash and movement retain their directional controls.

The actor sees delayed enemy measurements. A measurement reaches the actor only if the target was visible at the sampled tick and is still visible now. The visibility flag reports current line of sight. The enemy fighter token becomes available when the first visible sample arrives. Concealment immediately masks enemy fighter features, enemy entities and targeted attack. The last delivered position sets the reference direction for discrete actions. Until the first sighting, the actor uses its own facing. These additional global features are available through `global_fields(True)` in the Python arena module.

| Actor features | Representation |
| --- | --- |
| `enemy_visible`, `self_in_bush` | Binary indicators |
| `last_seen_x/y` | Last observed world position projected onto the observation axes and divided by the arena radius |
| `time_since_last_seen` | Age of the last measurement divided by the match time limit. An unseen opponent starts with position (0, 0) and age 1 |
| `bush1_x/y`, `bush2_x/y`, `bush_radius` | Centers relative to the observer in the same axes, sorted by projected position. All lengths are divided by the arena radius |

The training critic and its command-value head receive current fighter state and exact enemy displacement from the actor's known position in units of 300. The auxiliary belief target clips that displacement. Full-state simulator search requires open terrain. The fog profile uses RIPO, reverse-KL EMAgnet, MixedLeague and a privileged-Q regret weight of 0.05. [Training profile](../configs/lol_aatrox_bushes/) · [Two-update BF16 check](../configs/checks/lol_bushes_smoke/)

## Live play and replays

Launch `bash scripts/web.sh lol` with `aiohttp` installed. The workbench discovers policies and replay JSON under version-local `data/`; use `--runs` to change the catalogue. Local assets can be supplied with `--assets`. The adapter includes five named heuristic bots from the v6 arena.

Selecting a bush-trained checkpoint loads its terrain in the workbench. The live feed shows the human seat’s current vision and omits opponent policy telemetry. Both bushes and each fighter’s visibility are recorded for the full post-game replay.
