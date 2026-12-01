# LoL 1v1

The native C++17 arena supports the [13-champion roster](../spec/ROSTER13.md). Rules and champion attributes are in [the mechanics contract](../spec/MECHANICS.md) and the [champion specs](../spec/champions/). The environment setting `champions` selects the training roster by ID or with `all`. Use `bash scripts/build.sh --lol` to install the version-local `_arena` extension.

The actor encodes visible entities, then uses a residual LSTM for belief state. The auxiliary heads predict health differences and privileged enemy position, velocity and cast labels. The optional privileged critic has its own encoder and recurrent state. Commands use the arena's legal mask. Direction uses a per-command 32-way head and distance uses a five-way head conditioned on command and direction. Disabled branches use the native zero index. Setting `prior_mode = none` removes the directional aim-bias parameter. The game default initializes the directional prior at 1.1 toward the opponent.

Launch `bash scripts/web.sh lol` with `aiohttp` installed. The workbench discovers policies and replay JSON under version-local `data/`; use `--runs` to change the catalogue. Local assets can be supplied with `--assets`. The adapter includes five named heuristic bots from the v6 arena.
