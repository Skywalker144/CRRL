# LoL top lane 1v1

Two Aatroxes play a continuous, symmetric top lane. Each native game advances six 30 Hz physics ticks per decision (0.2 s). It stops on the first tick with a champion death, a destroyed enemy Tier-1 turret, or at least 100 last hits. Both seats submit their orders against the same pre-action state. Damage on one tick resolves together, so a multi-kill can carry CS past 100. If both seats win on the same tick, they draw. The default 900 s timeout also scores a draw. Seat-zero scores are 1 for a win, 0.5 for a draw and 0 for a loss.

## Build and play

Run from `/home/sky/RL/SPLab/SPLab_V0`. The build needs a C++17 compiler with OpenMP and the invoking interpreter’s Python and pybind11 headers. The script also recognizes the headers bundled with PyTorch. It installs the ABI-specific extension directly in `python/splab/games/lol_toplane/`. Native play needs NumPy. Policy training also uses PyTorch.

```bash
export PYTHONPATH="$PWD/python"
PY=/home/sky/miniconda3/envs/pytorch/bin/python
"$PY" cpp/lol_toplane/build_toplane.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -m pytest -q -s tests/test_lol_toplane.py
"$PY" -m splab.games.lol_toplane.replay_html /tmp/toplane-match.html --seed 19
```

Open the HTML file locally. The replay embeds its frames and map geometry. Its controls support playback speed, scrubbing and a camera that follows the champions. Q telegraphs show the outer hitbox and sweet spot. The two HUDs show HP, level, gold, CS and inventory. [Replay recorder and canvas](../python/splab/games/lol_toplane/replay_html.py)

```python
from splab.games.lol_toplane import Batch
from splab.games.lol_toplane.bots import actions

batch = Batch(games=64, threads=4, seed=19, start_level=1, enable_shop=True, max_time=900)
public = batch.obs()
done, score = batch.batch_step(actions(public))
print(batch.status(0))
```

`batch_step` accepts integer arrays shaped `[games, 2, 4]` or `[2 * games, 4]`. It returns one terminal flag and one seat-zero score per game. Read the score on a terminal flag. Native terminal games freeze until `reset_done()`. The SPLab training session automatically resets completed games after returning their terminal transition. Evaluation retains the terminal state.

## Map, vision and waves

The lane runs from x = −4200 to +4200. The red seat reflects x, so forward is always positive x for the policy. The outer wall and its three elliptical bushes stay at positive y in both frames. Fountains are centered at x = ±3850 with a 290-unit shop radius. Towers stand at x = ±2350, y = −145. Wall contours clamp movement and solid tower disks displace units to their perimeter. Flash lands inside the playable geometry. Each seed sets a shared formation offset for both waves. [Map and visibility](../cpp/lol_toplane/world.cpp)

Champions, minions and turrets grant vision out to 1050, 800 and 1095 units respectively. A target in brush also needs a spotter in the same bush, a facecheck within 100 units, or an active reveal from its attack or spell. Reveals still require a vision source. Targeted attacks check sight both at selection and impact. Q and W resolve geometrically through fog.

The first wave leaves at 5 s. Every 30 s thereafter, each side spawns three melee and three caster minions. Every third wave adds a cannon. Minions march around their own tower, pursue a recently aggressive enemy champion within 650 units, then seek nearby enemy minions, the opposing tower and the opposing champion in that order. Caster and cannon attacks have travelling projectiles.

| Minion | Last-hit gold | Nearby solo XP |
| --- | ---: | ---: |
| Melee | 21 | 60.45 |
| Caster | 14 | 29.76 |
| Cannon | 60 | 93 |

Only the champion dealing the killing blow gains CS and the bounty. An enemy minion death within 1400 units grants XP even when an allied minion or turret gets the kill. Both champions start with 500 gold and accrue 2 gold/s. XP thresholds and the level cap of 11 are defined with the unit and item tables. Leveling increases maximum and current HP, AD, armor, magic resistance and attack speed. [Native tables](../cpp/lol_toplane/lane.hpp)

Turrets have 5000 HP, 40 armor, a 775-unit targeting radius and a 1.2 s attack interval. The first shot deals 150 raw physical damage. Consecutive impacts on the champion deal 1.4×, 1.8×, then 2.2× base damage, capped at 2.2×. Changing target clears the ramp. Damaging the turret’s allied champion inside its range creates a 2.5 s retaliation window. The turret chooses the visible enemy aggressor in range, then cannon, melee, caster and finally champion. Distance breaks ties within a minion class. A turret without an enemy minion in range takes 20% of incoming physical damage before armor. [Combat and targeting](../cpp/lol_toplane/combat.cpp)

## Controls

An action contains `(command, direction, distance, shop_item)`. Direction is one of 32 bearings in the seat frame. Index 0 points down lane and 8 points toward the outer wall. Distance has five bins. Inactive factors take index zero. `Batch.legal_mask()` returns `legal_cmd` and `legal_shop` for each seat. An in-range but currently illegal command becomes Wait. Invalid shapes, types or factor indices raise an error.

| Command | Active factors | Effect |
| --- | --- | --- |
| WAIT / STOP | — | Continue ongoing orders or explicitly stop movement and cancel a cancellable action |
| MOVE | Direction, distance | Walk toward a point 120–1000 units away, clamped to terrain |
| ATTACK / LAST_HIT / SIEGE | — | Basic attack the visible enemy champion, lowest-HP visible enemy minion in reach, or enemy turret |
| Q | Direction | Advance the three-cast Darkin Blade sequence, with 0.60 s windup, 1 s recast interval and a 4 s recast window |
| W | Direction | Cast for 0.25 s and fire an 825-unit chain. The first enemy unit intercepts it. A champion hit is slowed and pulled back after 1.5 s if still in the tether |
| E | Direction, distance | Dash 75–300 units at 800 units/s. E also unlocks champion-damage healing |
| R | — | Cast World Ender in 0.25 s. Gain bonus AD, decaying move speed, increased size and amplified combat healing for 10 s |
| FLASH | Direction, distance | Blink 80–400 units on a 300 s cooldown |
| RECALL | — | Channel in place for 8 s and teleport to the friendly fountain. Champion or turret damage and accepted movement, attack or spell orders interrupt |
| POTION | — | Use an available charge when injured. Potion healing runs over 12 s |
| BUY | Shop item | Make the selected legal purchase at the friendly fountain |

Q unlocks at level 1, E at 2, W at 3 and R at 6. At level 6 the allocation is 3Q / 1W / 1E / 1R. Q1 is a 625 × 180 rectangle with a 150-unit distal sweet spot. Q2 is a widening trapezoid from −100 to +475 with a 120-unit distal sweet spot. Q3 is a 300-radius circle centered 200 units forward, with a 180-radius sweet spot. The three damage multipliers are 1, 1.25 and 1.5. Sweet spots add 75% damage and knock up for 0.25 s. E or Flash during windup shifts the impact origin. Deathbringer Stance supplies extra AA reach, target-health damage and healing. The lane uses the repository’s Aatrox combat reference and its own explicit wave, economy and tower constants. [Aatrox reference](../spec/aatrox_lv6.json) · [Lane hitboxes](../cpp/lol_toplane/lane.hpp)

## Dynamic shop

The fountain restores 10% of maximum HP per second in addition to base regeneration, and refills each Refillable Potion. The Buy head opens only if the current shop mask contains an item. Each purchase needs sufficient gold and either a free slot or a component it can consume. With six full slots, a matching upgrade can still replace its parts. Buying a completed item first credits owned direct components, then searches their recipes for available subcomponents. Each owned slot contributes credit at most once. Two Long Swords reduce Warhammer to 400 gold. Warhammer, Ruby Crystal and Pickaxe reduce Sundered Sky to 425 gold.

| Shop ID | Item | Total gold | Stats and recipe |
| ---: | --- | ---: | --- |
| 0 | Health Potion | 50 | One charge heals 120 HP over 12 s |
| 1 | Refillable Potion | 150 | Two charges, each healing 100 HP over 12 s |
| 2 | Boots | 300 | +25 move speed |
| 3 | Cloth Armor | 300 | +15 armor |
| 4 | Long Sword | 350 | +10 AD |
| 5 | Ruby Crystal | 400 | +150 HP |
| 6 | Doran’s Blade | 450 | +10 AD, +80 HP, 3.5% omnivamp |
| 7 | Doran’s Shield | 450 | +110 HP, missing-health-scaled regeneration for 8 s after damage |
| 8 | Pickaxe | 875 | +25 AD |
| 9 | Caulfield’s Warhammer | 1100 | 2 × Long Sword. +25 AD, +10 ability haste |
| 10 | Plated Steelcaps | 1100 | Boots + Cloth Armor. +45 move speed, +20 armor, 10% reduction to champion and minion basic-attack physical damage |
| 11 | Sundered Sky | 2800 | Warhammer + Ruby Crystal + Pickaxe. +50 AD, +350 HP, +15 ability haste |

Set `enable_shop=False` to mask the entire Buy branch. The bot uses the public mask to purchase starter gear and components, last-hits weakened minions, avoids unescorted turret dives and retreats to recall when low. [Shop implementation](../cpp/lol_toplane/world.cpp) · [Lane bot](../python/splab/games/lol_toplane/bots.py)

## Actor, critic and registration

The native API returns interleaved rows `[game0 blue, game0 red, …]`. The `FIELDS` mapping names the columns in raw game units. Float arrays contain the global state, two fighter rows and lane entities. Boolean masks identify usable tokens. The two tower locations and three bushes are public map geometry. An unseen enemy tower has a visible flag of zero and masked current HP. Hidden enemy fighters have a zeroed row and a false fighter mask. The actor retains the last seen position and elapsed time. Hidden minions and projectiles never occupy public entity rows. Padding capacity follows the wave clock so movement in fog cannot disclose a unit through the tensor shape.

`obs()` feeds the actor. `priv_obs()` supplies training and spectator tools with both champions’ locations, HP, inventories, gold and timers, plus minion and turret targeting, aggro and attack state. `Adapter.session(..., training=True).observe(training=True)` requests the private stream for enabled critic heads. The stateless actor uses global and fighter queries to attend over the entity set, then applies Transformer blocks. The normalized SPLab action tree conditions direction on command, distance on command and direction, and item choice on Buy and the native shop mask. The independent privileged encoder supplies state-value and all-command Q logits. [Observation schema](../cpp/lol_toplane/observation.hpp) · [Policy and critic](../python/splab/games/lol_toplane/net.py) · [Adapter](../python/splab/games/lol_toplane/adapter.py)

The launcher loads the adapter through game name `lol_toplane`. The model-free production profile trains from terminal scores with RIPO, EMAgnet, mixed matchmaking and privileged Q. Each rollout starts fresh and spans the 900-second timeout. The environment identity includes the time limit, starting level and shop setting. The smoke profile shortens the timeout and runs one BF16 CUDA update with evaluation. [Production profile](../configs/lol_toplane_1v1/) · [Smoke profile](../configs/checks/lol_toplane_smoke/)

```bash
bash scripts/build.sh --lol
bash scripts/run.sh check-config --config configs/lol_toplane_1v1
bash scripts/run.sh run --config configs/checks/lol_toplane_smoke
bash scripts/run.sh run --config configs/lol_toplane_1v1 --hours 8
```

## Throughput

The dedicated pytest benchmark records the legal orders of 64 simultaneous bot mirrors. It replays identical orders on four OpenMP workers from simulated seconds 13–77, covering three waves. Each repetition advances 20,480 game decisions. Timing includes the Python/native call, action validation and terminal outputs. The observation measurement additionally constructs both seats’ actor arrays and legal masks before every step. Bot decision generation runs before timing. The test compares the end states across repetitions.

| Timed operation | Game-steps/s |
| --- | ---: |
| Native batch step | 2,385,961 |
| Public observations and batch step | 1,119,040 |

Median of five repetitions on an Intel Core Ultra 7 265K, GCC 13.3 with `-O3 -fopenmp`, Python 3.10. One game-step includes both seats and six physics ticks. The focused suite also runs an actual shared-trainer optimizer update on CPU and CUDA, including the privileged all-command Q loss, and exercises offline replay playback in a locally available Chromium browser. [Verification and benchmark](../tests/test_lol_toplane.py)
