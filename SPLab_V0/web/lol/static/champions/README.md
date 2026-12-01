# 英雄渲染插件

`registry.js` 按快照中的 `player.champion`、顶层 `champion` 依次选取 ID，缺省为 `aatrox`。大厅和技能栏采用国服中文名称，英文名称由目录接口提供。六个内建 ID 和有效的新 ID 都会请求本地资产接口。缺少模型或图标时，对应位置使用内建程序化示意素材。

## 添加英雄

1. 新建 `<id>.js`，参考 `aatrox.js` 导出配置，在 `registry.js` 的映射中注册。ID 使用小写 ASCII 字母、数字、短横线或下划线。
2. 提供头像、等级、攻速、目标身高、技能图标及冷却字段。分段技能按顺序提供图标数组。配置的 `createFallback(teamColor)` 返回 `{root, pose}`，接收动作状态、进度、朝向相关快照和攻击距离。角色原点在脚底，局部正 Y 向上、正 Z 向前。
3. 为 `idle`、`run`、`attack_1`、`attack_2`、`attack_passive`、`q1`、`q2`、`q3`、`w`、`e`、`r_cast`、`airborne`、`death` 提供动画别名。每席持有独立的骨骼和 `AnimationMixer`。导入资产缺少特定动画时会尝试待机动画。英雄配置可以覆写 VFX 配色，也可以用 `drawEffects(fx, frame, seat)` 追加本英雄的程序化效果。
4. 为录像快照提供 `player.champion`。渲染插件可独立开发，新增可玩的裁判角色仍需独立定义对应战斗规则。

## 安装本地资产

资产根目录默认为 `web/local_assets/`，可用 Web 服务的 `--assets` 覆盖。把有权使用的 `model.glb` 和按技能键命名的图标放进 `champions/<id>/`，重新打开页面即可加载。GLB 使用 glTF 2.0，建议内嵌纹理和缓冲区。可选的 `manifest.json` 提供图标映射、动作别名和模型校准。服务从同源目录返回实际存在的文件。

```bash
./scripts/fetch_assets.sh --champion aatrox --import-glb /path/to/authorized/model.glb
./scripts/fetch_assets.sh --champion aatrox --skin base --patch latest --source /path/to/authorized/source.json
./scripts/fetch_assets.sh --champion jayce --asset-root /path/to/authorized/champions
./scripts/fetch_assets.sh --champion ahri --data-dragon-data 16.23.1 --locale zh_CN
```

`--asset-root` 可指向包含 `<id>/` 的资产根目录或角色目录，优先读取 `source.json`，其次读取 `manifest.json`，也支持直接识别裸文件。`--source` 接受本地 JSON 或有权使用的包清单 HTTP(S) URL，支持 `{champion}`、`{skin}`、`{patch}`，文件路径相对于源清单。`--data-dragon-data` 打印官方版本化角色数据 JSON 地址。可在源清单中用 `"model": "model.glb"` 代替 `skn`、`skl`、`clips` 和 `textures`。

```json
{
  "skn": "guard.skn",
  "skl": "guard.skl",
  "textures": {"*": "body.tex", "weapon": "sword.dds", "wings": "wing.tex"},
  "clips": {"guard_idle": "animations/idle.anm", "guard_run": "animations/run.anm"},
  "animations": {"idle": "guard_idle", "run": "guard_run"},
  "icons": {"portrait": "portrait.png", "p": "passive.png", "q1": "q-one.png", "q2": "q-two.png", "q3": "q-three.png"},
  "transform": {"yaw": 0, "offset": [0, 0, 0]}
}
```

图标键为 `portrait p q q1 q2 q3 w e r f`，杰斯锤形态使用 `hammer_q hammer_w hammer_e hammer_r`。直接放入目录时使用同名 PNG、WebP 或 JPEG，例如 `q.png`。`q1`、`q2`、`q3` 支持分段覆盖，`q` 可作通用 Q 图标。`transform.scale` 覆盖按包围盒计算的缩放，`yaw` 使用弧度，`offset` 使用缩放前的模型单位。地表贴图可放在 `arena/floor.webp`，可选同目录的 `floor_normal.webp` 和 `floor_roughness.webp`，也支持 PNG 和 JPG。

脚本会尝试本机 `lol2gltf`，可用 `--python-only` 强制使用 NumPy/Pillow 转换。Python 路径处理 SKN 0/1/2/4、现代与旧版 SKL、ANM 3/4/5 和压缩 ANM，以及 BGRA、BC1、BC3、BC7 TEX 和 Pillow 支持的 DDS。压缩 ANM 的稀疏关键帧以 glTF 线性插值导出。`--procedural` 可生成兜底清单。 [LeagueToolkit](https://github.com/LeagueToolkit/league-toolkit) · [Khronos glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)

Three.js r180 的核心、GLTFLoader、SkeletonUtils 及其依赖从 npm 本地 vendoring，许可证见 [vendor/LICENSE](../vendor/LICENSE)。升级版本时从同一 npm tarball 更新这些文件。
