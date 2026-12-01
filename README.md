# SPLab

**SPLab** 是面向实时、部分可观测、二人零和对抗游戏的统一自博弈强化学习（Self-Play RL）研究框架，当前内置两类截然不同的实时动作游戏作为对照试验床：

- **LoL 1v1**（C++17 原生引擎，13 英雄，`cmd → dir → dist` 三级条件动作，循环 EntityTransformer + ResidualLSTM + 特权 Critic，配套 3D Web 对战台）
- **Clash Royale Battle**（Java/JPype `crforge` 引擎，`cmd → pos` 二级条件动作，无状态置换等变 BattleNet + CUDA Graph 推理，配套浏览器对战与 HTML 回放）

两款游戏共享同一套游戏无关的自博弈算法内核、分层配置文件体系、多臂对照实验调度器（`autoexp`）与全局锦标赛评测体系（`autoelo`：Bradley–Terry Elo、Projected Replicator Dynamics、精确对称 Nash LP 与可利用度分析）。

## 核心研究轴

在 `SPLab` 中，四条正交算法轴全部通过配置碎片（`@include`）自由组合，可在 LoL 与 CR 上运行完全一致的对照消融实验：

1. **策略优化目标（Surrogate）**：`ppo`、`ripo`、`ripo_factored`、`neurd`（DeepNash）
2. **正则化与磁铁（Magnet / KL）**：`none`、`uniform`（Ataraxos 动态阻尼）、`emagnet_rev` / `emagnet_fwd`（参数空间 EMA）、`window_rev` / `window_fwd`（滑动滞后快照）、`mix_rev`（比例跨度算术混合 Reverse KL）、`rnad`（分段固定磁铁）
3. **探索与先验（Exploration & Priors）**：`none`（纯零先验）、`entropy_floor`、`entropy_barrier`（单侧目标熵铰链），以及可完全关闭的游戏人工先验开关
4. **对手池与博弈调度（League / Meta-Solver）**：`selfplay`、`uniform_fsp`、`stratified_pfsp`（分层全历史 + GPU 活跃池轮换）、`league`（世代 Main + Exploiter）、`p2sro`（Pipeline PSRO + PRD/Nash 元求解器）

## 目录导航

本项目采用多版本演进目录结构，默认始终在版本号最高的主线目录开发：

- **最新主线版本**：[SPLab_V0](SPLab_V0/README.md)
- **项目开发约定与版本路由**：[AGENTS.md](AGENTS.md)
- **研究与工程规范**：[RULES.md](RULES.md)
- **新建版本脚本**：[new_version.sh](new_version.sh)
