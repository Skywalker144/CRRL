# Multi-champion integration contract

- Stable champion IDs follow the order in [the 13-kit contract](ROSTER13.md). A spec defines timing in seconds and geometry in arena units. Every spec in a match shares timing, bounds and spawn settings.
- `Duel(spec, seed)` accepts a spec or ordered pair. `Batch(spec, count, seed, threads, mirror)` accepts a spec, pair, or pool. A pair is randomized by seat unless `swap=False`. Pools of three or more draw both seats with replacement.
- Observations are dictionaries of contiguous NumPy arrays. Leading dimensions are absent for a single Duel seat and `(envs, 2)` for Batch. Python exposes `OBS_NAMES`, `OBS_SHAPES`, `FIELDS`, and `ENTITY_KINDS` from the native schema.
  - `global_feat` and `fighter_feat` hold float32 features. The fighter axis is always `[own, enemy]`. `global_cats` and `fighter_cats` use uint8 IDs.
  - `entity_feat`, `entity_cats`, and `entity_mask` hold the nearest 24 entities across both seats, in observer-relative mirrored coordinates. The category columns are family, unified kind, and owner. Absent slots have a false mask and zero payload.
  - `legal_cmd`, `uses_dir`, and `uses_dist` are boolean arrays indexed by command. The action factors have sizes 8, 32, and 5. Direction is relative to the delayed enemy bearing. Reflection maps direction `d` to `(NUM_DIRS - d) % NUM_DIRS`. An unused factor is canonically zero. Continuous point input stays in arena coordinates.
  - `observe_privileged()` adds `privileged_feat`, `belief_target`, and `belief_cast`. The primary view uses the instantaneous enemy position. The supplemental features describe the actor's previous action and partial visibility. Belief position residuals are divided by 300, clipped to ±2, and projected into the delayed Actor frame. True enemy velocity uses that same frame and the enemy's base move speed.
- Snapshots keep the old player and top-level keys. Added player keys include `champion`, `hp_max`, `timings`, `resource`, `resource_max`, `resource_type`, `shield_phys`, `shield_magic`, `shield_all`, `form`, `alt_cds` (`q`, `w`, `e`), `stacks`, `buff_active`, `buff_left`, `q2_ready`, `wall_hang`, `untargetable`, `charm`, `stun`, `knockback`, `r_charges`, `w_charges`, `attack_range_base`, `aa_edge_range`, and `aa_range`. `zones` and `missiles` expose `kind`, `seat`, `pos`, `dir`, `radius` and available geometry (`inner_radius`, `angle`, `from`, `to`, `left`, `returning`, `accelerated`). Use zone kinds `aatrox_tether`, `darius_q`, `camille_w`, `camille_cage`, `camille_hook`, `jayce_gate`, `jayce_field`, and `renekton_storm`. Missile kinds include `aatrox_w`, `ahri_q`, `ahri_w`, `ahri_e`, `ahri_r`, `jayce_q`, and `ranged_aa`. Events retain `type`, `seat`, `pos` and use extended kinds `shield_absorb`, `shield_break`, `charm`, `stun`, `knockback`, `form_change`, `bloodrage`, and `true_dmg`.
- Deployable checkpoints use version 4 and record EMA weights, recipe, spec and champion IDs. Training checkpoints also retain the optimizer, critic, magnet, opponent pool, PFSP assignments, RNG, native arena state, and each model's LSTM state. Active observation prefixes are compressed field by field with exact storage dtypes.
- RIPO factored and the forward EMA magnet are enabled by default, alongside the privileged critic and PFSP. PPO, RIPO, reverse EMA magnet and uniform magnet remain CLI-selectable. Command and conditional direction KL and entropy are analytic. Conditional distance terms use the rollout's sampled command and direction and are averaged across active steps.
- `darius_e`, `akali_q`, and `syndra_e` include cone range, full angle in radians, and direction in the cast zone and impact event. `irelia_w` reports the capsule segment and half-width. `hwei_ee` reports the warning object's activation time and rectangle corners, with the same rectangle in the impact event's `castZone`.

## 26.23 六级数值来源

五份多英雄参数表与剑魔参数使用同一补丁口径。基础属性、成长、攻击比率、体型及技能选择优先核对固定版本的 `CharacterRecord` 和 `SpellObject`，并与 Riot Data Dragon 16.23.1 交叉验证。无装备、符文、额外 AD 或 AP。常规加点为 3Q / 1W / 1E / 1R，杰斯为 3Q / 1W / 2E，R 为固有形态切换。 [Riot 26.23 公告](https://www.leagueoflegends.com/en-us/news/game-updates/league-of-legends-patch-26-23-notes/) · [Data Dragon 文档](https://developer.riotgames.com/docs/lol#data-dragon)

| 英雄 | 六级 HP / HP5 | 六级 AD / 护甲 / 魔抗 | 六级攻速 | 资源上限 / 五秒回蓝 | Q / W / E / R 冷却（秒） |
| --- | --- | --- | --- | --- | --- |
| 德莱厄斯 | 1102.3 / 13.7525 | 83.75 / 57.54 / 40.0975 | 0.6496875 | 492.1 / 7.9825 | 6.5 / 5 / 26 / 120 |
| 雷克顿 | 1098.45 / 10.9625 | 85.3925 / 55.54 / 36.0975 | 0.737235625 | 100 怒气 | 7 / 16 / 16 / 120 |
| 卡蜜尔 | 1041.05 / 11.66 | 83.01 / 52.775 / 40.0975 | 0.707595 | 580.4 / 11.1125 | 7 / 12 / 16 / 140 |
| 阿狸 | 1000.8 / 4.87 | 64.85 / 37.59 / 35.135 | 0.7223125 | 516.75 / 11.16 | 7 / 9 / 12 / 140 |
| 杰斯 | 1020.55 / 8.37 | 75.7875 / 41.75 / 35.135 | 0.735973 | 552.75 / 9.16 | 炮 8 / 13 / 16 / 6；锤 12 / 10 / 18 / 6 |

成长倍率为 3.95。攻速成长乘攻速比率，阿狸使用 0.625，比基础攻速 0.668 低。`resource.max` 和 `resource.regen` 已折算成六级值，法力回复以五秒为单位。雷克顿的 `resource.regen` 在裁判中代表脱战后每秒扣除的怒气。

- 德莱厄斯基础护甲 37，E 一级冷却 26 秒。26.21 公告及客户端旧 `cooldownTime` 字段的 Q 三级记录为 7 秒，同补丁客户端 `Cooldown.values` 与 Data Dragon 16.23.1 均记录为 6.5 秒，参数采用同版本一致值。 [德莱厄斯客户端数值](https://raw.communitydragon.org/16.23/game/data/characters/darius/darius.bin.json) · [Data Dragon](https://ddragon.leagueoflegends.com/cdn/16.23.1/data/en_US/champion/Darius.json) · [Riot 26.21 公告](https://www.leagueoflegends.com/en-us/news/game-updates/league-of-legends-patch-26-21-notes/)
- 雷克顿使用 80 判定、50 寻路和 125 选择半径。Q 普通形态按 120 原始伤害和 28 对英雄治疗配置，W 一级为 `10 + 1.5 × 总 AD`，R 一级为每秒 60 魔法伤害。 [雷克顿客户端数值](https://raw.communitydragon.org/16.23/game/data/characters/renekton/renekton.bin.json) · [Data Dragon](https://ddragon.leagueoflegends.com/cdn/16.23.1/data/en_US/champion/Renekton.json)
- 卡蜜尔使用 4.5 护甲成长、32 基础魔抗及 `375 + 52 × 3.95` 法力。六级被动是 10% 最大生命值护盾和 14 秒冷却。W 的 12 秒来自新版 `Cooldown.values`，与 26.16 公告一致。 [卡蜜尔客户端数值](https://raw.communitydragon.org/16.23/game/data/characters/camille/camille.bin.json) · [Data Dragon](https://ddragon.leagueoflegends.com/cdn/16.23.1/data/en_US/champion/Camille.json) · [Riot 26.16 公告](https://www.leagueoflegends.com/en-us/news/game-updates/league-of-legends-patch-26-16-notes/)
- 阿狸使用 104 生命成长、4.2 护甲成长、2.2% 攻速成长及 140 秒一级 R 冷却。Q、W、E、R 各段基础伤害分别取 85、40、80、75。 [阿狸客户端数值](https://raw.communitydragon.org/16.23/game/data/characters/ahri/ahri.bin.json) · [Data Dragon](https://ddragon.leagueoflegends.com/cdn/16.23.1/data/en_US/champion/Ahri.json)
- 杰斯使用客户端 120 选择半径。炮形态射程从锤形态 125 加上形态技能的 375 得到 500。两组技能分别读炮、锤的客户端技能字段，Data Dragon 合并记录的 Q/W/E 对应锤形态。 [杰斯客户端数值](https://raw.communitydragon.org/16.23/game/data/characters/jayce/jayce.bin.json) · [Data Dragon](https://ddragon.leagueoflegends.com/cdn/16.23.1/data/en_US/champion/Jayce.json)

### 裁判映射与近似项

- 配置中的 `ad` 系数使用总 AD，`bonus_ad` 系数使用当前总 AD 减去六级基础 AD。德莱厄斯血怒提供 55 额外 AD。出血每层五秒共结算四跳，总伤害为 `18 + 0.30 × 额外 AD`。R 一级为 `125 + 0.75 × 额外 AD`，每层出血提高 20%。
- 雷克顿 Q 使用 400 半径，R 生效时扩大至 480，通过目标碰撞圆与技能圆的相交判定命中。Q 和 E 分别配置普通与强化伤害。E 的 1095 速度代入了 750 加基础移速 345。R 光环半径和 Q 前摇为场景近似。
- 卡蜜尔的环形墙、E 两段共用速度、R 跃起时长、选边和普攻节奏遵循裁判实现。客户端 1400 是钩索弹道速度，裁判将它同时用于 E 的位移。R 半径使用 `RCircleRadius` 425。
- 阿狸 Q 采用 970 飞行距离和 100 弹道半宽，往返加减速曲线以定速分段近似。W 通常在 550 内索敌，近期命中的普攻或魅惑将范围提高至 725。R 在突进结束后发射灵魄弹。
- 杰斯炮 Q 的弹道半宽为 70，爆炸半径为 175，穿门后速度为 2350、爆炸半径为 250。锤 W 的 140 总伤害用四秒、每秒 35 配置。炮锤共用一个普攻前摇比例。
