# Isaac Sim 实验复习与复现指南

整理于 2026-12-02。第一次复习，建议先跑**三杯空杯搬运**：用同一个布局看抓取过程，再读真实夹爪偏差和整单结果。之后按兴趣选定量倒水、流水线、动态分拣或人机对战。下面的数字来自已保存的仿真记录，本次整理核对了入口、参数和结果文件。

## 先跑通一单

本机实测环境为 Windows、Isaac Sim 6.2 系列和 RTX 4090。请在本机 **Isaac Sim 安装根目录**（含 `isaac-sim.bat` 和 `python.bat`）打开 PowerShell。以下命令切换到公开仓库的本地工作副本；若在另一台机器复现，把第二行换成实际克隆目录。

```powershell
$env:ISAAC_SIM_ROOT = (Resolve-Path .).Path
Set-Location .\projects\isaac-sim-fluid-lab
git rev-parse --short HEAD
.\training_lab\cup_handling\train_three_cup_directions.bat --demo --seed 4289342
```

观察三杯落在哪一格、途中有没有倒杯，以及放开后能否站稳。该种子在演示首次播放和点击 **Play** 重播时都放稳了 3/3 杯。去掉 `--demo --seed 4289342` 会开始一轮新训练。若要对照本文整理时的代码，可查[实验源码快照 e851937](https://github.com/LHappyCureall/isaac-sim-fluid-lab/tree/e851937db2b077c811f8bf2e358530d3b336feda)。复现实测时同时记录代码版本、模型和种子，三者都会影响结果。[三杯训练与验收说明](../training_lab/cup_handling/vision_training/THREE_CUP_DIRECTIONS.md)

**第一次换机器**，先确认 SDK 中有示例马克杯的网格与碰撞描述，以及已转换的 Panda USD。抓杯程序支持用 `CUP_CELL_FRANKA_USD` 指向准备好的模型。40 mL 手动工位和连续分装还会核对本地输入或关节轨迹缓存。公开仓库提供源码、部分已验收参数和精选结果，SDK、原始训练数据及第三方资产需在本机准备。[杯子资产与尺寸](../projects/franka_cup_cell/README.md) · [外部依赖](../THIRD_PARTY_NOTICES.md) · [分装运行条件](DISPENSING_20261130.md)

## 抓杯和 milkcrown 文件速查

### 抓杯演示、续训与抓法修改

下面的命令在 `training_lab/cup_handling/` 目录中运行。例如，从仓库根目录先执行 `cd .\training_lab\cup_handling`。BAT 会启动 SDK Python 并加载所需模块。

| 想做什么 | 平时运行 | 想改行为时看哪里 |
| --- | --- | --- |
| **演示三杯分别向不同方向抓偏** | `.\train_three_cup_directions.bat --demo --seed 4289342`。一单结束后点 **Play** 重播 | [directional_cell.py](../training_lab/cup_handling/vision_training/directional_cell.py) 给每只杯的首次接近加偏差，并在夹爪接触前实测纠偏前后的距离。 |
| **继续训练三杯独立纠偏** | `.\train_three_cup_directions.bat`，每轮生成新订单 | [train_cup_directions.py](../training_lab/cup_handling/vision_training/train_cup_directions.py) 的 `RADII` 设置偏差长度，`offsets()` 设置三个方向的最小夹角。[regrasp_policy.py](../training_lab/cup_handling/vision_training/regrasp_policy.py) 拟合纠偏方向、距离和干预阈值。 |
| **演示或续训随机 1–5 杯** | 演示用 `.\train_random_cups.bat --demo`。训练一轮用 `.\train_random_cups.bat`，三轮加 `--rounds 3` | [random_cups_demo.py](../training_lab/cup_handling/vision_training/random_cups_demo.py) 管播放、暂停和重播。训练转给 [run_promoted_cups.py](../training_lab/cup_handling/vision_training/run_promoted_cups.py)，它载入已验收策略，复用 [train_random_cups.py](../training_lab/cup_handling/vision_training/train_random_cups.py) 的采样、拟合与执行函数。 |
| 重跑基础视觉课程或早期三杯对照 | `.\play_visual_cups.bat` 看基础演示，`.\train_visual_cups.bat` 复测固定课程。`.\train_adaptive_regrasp.bat` 跑共享偏差方向的三杯实验 | [train.py](../training_lab/cup_handling/vision_training/train.py) 管杯心定位、条件重抓和输送带选杯三阶段。[adaptive_regrasp.py](../training_lab/cup_handling/vision_training/adaptive_regrasp.py) 用新订单累积训练样本，同单三杯共享一个偏差方向。 |

**改效果时，先定位到动作发生的环节。** 杯心识别有偏差，看 [vision.py](../training_lab/cup_handling/vision_training/vision.py) 的 RGB 分割和像素到桌面坐标变换。想改抬升、搬运或落稳判定，看 [cell.py](../training_lab/cup_handling/vision_training/cell.py)。想改首抓悬停时如何纠偏、试抬失败后如何重拍，看 [regrasp_cell.py](../training_lab/cup_handling/vision_training/regrasp_cell.py)。随机订单的杯位、朝向和首抓偏差由 [random_orders.py](../training_lab/cup_handling/vision_training/random_orders.py) 的 `fixture()` 生成，多杯工位由 [random_cup_cell.py](../training_lab/cup_handling/vision_training/random_cup_cell.py) 实现。

**复习靠边 B 杯倾倒那一单**，可以从复现故障读到策略对照。[edge_diagnose.py](../training_lab/cup_handling/vision_training/edge_diagnose.py) 记录失败单，[edge_policy.py](../training_lab/cup_handling/vision_training/edge_policy.py) 让机械臂在拍照前移开，[edge_trials.py](../training_lab/cup_handling/vision_training/edge_trials.py) 标定纠偏阈值，[edge_match.py](../training_lab/cup_handling/vision_training/edge_match.py) 把冻结候选与当时采用的策略放到相同新布局中比较。[故障图与实测结论](../training_lab/cup_handling/vision_training/EDGE_RECOVERY.md)

**复习四杯靠边时的 A 杯落点**，可对照夹持偏心、松手后的 8 mm 位置判据与新旧策略的配对成绩。[故障复现与参数训练](FOUR_CUP_SLOT_CENTERING.md)

**查成绩**时，最近的三杯独立方向实验看 [review_cup_directions.py](../training_lab/cup_handling/vision_training/review_cup_directions.py)。基础课程看 [review.py](../training_lab/cup_handling/vision_training/review.py)。早期共享偏差实验看 [review_adaptive.py](../training_lab/cup_handling/vision_training/review_adaptive.py)。随机杯的 [review_random_cups.py](../training_lab/cup_handling/vision_training/review_random_cups.py) 还会用新布局实测冻结策略。[edge_review.py](../training_lab/cup_handling/vision_training/edge_review.py) 和 [edge_match_review.py](../training_lab/cup_handling/vision_training/edge_match_review.py) 分别核对靠边实验和新布局对照。已发布的相机、接触阈值和纠偏模型在 [models 目录](../training_lab/cup_handling/vision_training/models)，本机每轮是否采用新模型看该轮 `complete.json` 的 `promoted`。

### milkcrown 水冠演示、外观与液体运动

工作站上，下面八个 Python 源文件都在 **SDK 根目录的 `training_lab/water_droplets/`**。GitHub 上，三个常用 Newton 文件放在仓库根目录，早期试验放在 `projects/droplet_impact_pilots/`。表中链接指向各自的公开源码。

| 想做什么 | 打开或修改哪个文件 | 操作 |
| --- | --- | --- |
| **平时演示水冠** | [droplet_milkcrown_newton_view.py](../droplet_milkcrown_newton_view.py) | 在本机 Isaac Sim 的 **Window → Script Editor** 打开此文件，点 **Run → Play**。在面板切换 **Surface / Particles / Both**，可在同一次撞击中对照粒子和连续液面。 |
| **改水色、透明水面或桌面** | [droplet_milkcrown_newton_surface.py](../droplet_milkcrown_newton_surface.py) | `TABLE_STYLE` 选桌面，`WATER_COLOR` 改水色，`WATER_ROUGHNESS` 改表面粗糙度。保存后重新打开并 Run 演示入口。只看连续水面也可直接运行 surface 版。 |
| **改液滴大小、落高或水冠运动** | [droplet_milkcrown_newton.py](../droplet_milkcrown_newton.py) | `RADIUS` 改液滴半径，`DROP_HEIGHT` 改初始中心高度，`FILM_DEPTH` 改液膜厚度，`VISCOSITY` 改黏度。修改后重新运行演示，让 Newton 从新初态求解。 |
| 对照早期画面和材质做法 | [droplet_milkcrown_newton_play.py](../projects/droplet_impact_pilots/droplet_milkcrown_newton_play.py)、[apply_water_material.py](../projects/droplet_impact_pilots/apply_water_material.py) | 前者是时间线驱动的粒子版，支持 Play / Pause / Stop。后者给已有水面单独应用透明材质。现在的 surface 版会自动应用水材质。 |
| 研究早期物理试验 | [droplet_milkcrown.py](../projects/droplet_impact_pilots/droplet_milkcrown.py)、[droplet_splash.py](../projects/droplet_impact_pilots/droplet_splash.py)、[droplet_run.py](../projects/droplet_impact_pilots/droplet_run.py) | 第一份用 PhysX PBD 模拟液滴撞薄液膜。第二份做基础液滴撞击。第三份无窗口运行 splash 并保存采样画面。 |

**水冠的迭代方式是改参数后重新仿真。** 复习物理效果时可固定相机和材质，只改一次落高，再用 **Both** 比较水冠展开。这里没有抓杯实验那样的订单训练和模型晋级流程。

本机 SDK 根目录里约 1 KB 的 `droplet_milkcrown_newton.py`、`droplet_milkcrown_newton_surface.py` 和 `droplet_splash.py` 负责将旧路径转到分类目录。当前本机的 view 和 surface 仍会通过这些入口加载依赖，修改时请打开 `training_lab/water_droplets/` 中的实现。根目录的 `robot_target_volume_*.py` 与 `train_target_volume_*.py` 属于机械臂定量倒水，入口另见[实验源码索引](EXPERIMENT_SOURCES.md)。

## 复现五杯订单与继续训练

[观看首页动画](../README.md#franka-五杯订单演示) · [打开完整 MP4](demos/franka_cup_orders.mp4)

```mermaid
flowchart TD
  start["进入 training_lab/cup_handling"] --> replay["复现录像 · 固定种子 9823、5 杯和公开模型"]
  replay --> play["相机定位 → 依序抓杯 → 同色格落稳"]
  play --> again["本单结束后点 ▶ Play 重播"]
  start --> train["继续训练 · 每轮生成新的 1–5 杯订单"]
  train --> fit["10 张训练订单 → 拟合并冻结候选策略"]
  fit --> compare["5 张验证订单 + 另 5 张测试订单 · 同布局对比新旧策略"]
  compare --> decision{"两组都满足替换条件？"}
  decision -->|是| use["下一轮使用新策略"]
  decision -->|否| keep["下一轮沿用原策略"]
```

**复现录像。** 在准备好 Isaac Sim 和杯子资产后，从仓库根目录打开 PowerShell。若使用单独的 GitHub 工作副本，先按[本机环境设置](#先跑通一单)设置 `ISAAC_SIM_ROOT`。

```powershell
cd .\training_lab\cup_handling
.\train_random_cups.bat --demo --count 5 --seed 9823 --checkpoint .\vision_training\models\edge_recovery_champion.json
```

种子固定布局和抓取顺序，`--checkpoint` 固定录像用的策略。第一遍自动开始，结束后点左侧 **▶ Play** 重播。录像中五杯全部通过双指搬运、松手落稳和最终位置检查。用仓库 BAT 对同一单复跑时，终端也输出 `passed True placed 5 tips []`。要改看本机当前策略和随机订单，运行 `.\train_random_cups.bat --demo`。

**继续训练。** 在同一目录选一种运行方式。

| 目的 | PowerShell 命令 |
| --- | --- |
| 训练一轮 | `.\train_random_cups.bat` |
| 训练三轮后退出 | `.\train_random_cups.bat --rounds 3` |
| 连续训练 | `.\train_random_cups.bat --continuous` |
| 让训练完成当前轮后退出 | 在另一个同目录终端运行 `.\train_random_cups.bat --stop` |

每轮采 10 张新订单，合并兼容的历史训练样本拟合抓前纠偏。验证和独立测试各用 5 张新订单，候选与原策略逐单配对。两组都须做到通过单数和放稳杯数不减、倒杯单数和倒杯数不增，并且通过单数增加或倒杯单数减少，才采用新策略。查看 SDK 的 `training_lab/runs/cup_handling/random_orders_clear_view/round_*/complete.json`，`promoted` 记录该轮是否替换，`groups` 给出各组成绩。[抓取与落稳判据](../training_lab/cup_handling/vision_training/RANDOM_CUPS.md) · [此前 20 张独立订单的对照结果](../training_lab/cup_handling/vision_training/EDGE_RECOVERY.md)

## 按问题找实验

| 想复习的问题 | 从哪里运行或回看 | 哪个结果值得对照 |
| --- | --- | --- |
| 同一次液滴撞击，粒子如何形成连续水面？ | [水冠三模式入口](../droplet_milkcrown_newton_view.py)，可在 Surface、Particles、Both 之间切换。 | 16 组早期工况留下了高度与径向扩展的末次采样；比较前先看各自的采样时刻。[采样表](../results/case_catalog_20261201/impact.json) |
| 机械臂如何知道倒了多少水？ | [精密 V2](../robot_target_volume_precision.py) 看粗倒、落稳复测和微量补水；[40 mL 手动工位](../robot_target_volume_40ml.py) 看快速回倾。 | V2 在 9 个独立条件上全进 ±0.1 mL，平均动作 51.04 秒。后来的固定 40 mL 测试按另一标准验收，10/10 满足 ±0.5 mL、24 秒回位、最多洒 1 粒；平均动作 4.95 秒，平均绝对误差 0.270 mL。[V2 对照](PRECISION_V2_20261122.md) · [40 mL 对照](UPSTREAM40_20261128.md) |
| 一管水、杯子连续换位，能否保持每杯等量？ | [连续线实录](demos/continuous_001.mp4) 或按[间歇线→匀速线流程](DISPENSING_20261130.md)运行。已有本机回放在 `droplet_out/pour_policy_conveyor/continuous_001/conveyor_10ml.usdc`。 | 固定 10 mL 匀速分装在 3 个新初态各倒 4 杯，12/12 在 ±0.5 mL 内，最大误差 0.178 mL、零洒出。改为宽窄杯交替、剂量变化后，最后一版 16/24 杯达标，整批 0/6。[固定剂量](../results/dispensing_20261130/continuous.json) · [变剂量](../results/case_catalog_20261201/conveyor.json) |
| 抓取训练中，相机、接触力和逐杯纠偏分别贡献了什么？ | 从[纯搬运三杯订单](../projects/franka_cup_orders/README.md)开始，再跑[视觉课程](../training_lab/cup_handling/vision_training/README.md)、[靠边抓杯](../training_lab/cup_handling/vision_training/EDGE_RECOVERY.md)和[独立方向训练](../training_lab/cup_handling/vision_training/THREE_CUP_DIRECTIONS.md)。另有[单杯料斗灌装再摆盘](../projects/franka_cup_cell/README.md)。 | 在视觉定位测试中，固定取杯位通过 6/20 单，RGB 定位通过 20/20。后续靠边测试中，拍照前让开杯口并调整阈值，整单通过由 14/20 升至 19/20，倒杯数由 2 降至 0。[视觉汇总](../results/franka_visual_cup_study_003.json) · [靠边对照](../results/franka_edge_cups_20261202.json) |
| 抓住物体并分类，和真正把物体投进筐有什么区别？ | [分拣演示与训练](../training_lab/tabletop_sorting/README.md)，含 12 种几何物品，每桌取 6 件。 | 独立测试 6/6 桌、36/36 件通过。额外延迟开爪 50 ms 时，12 件最终都进对筐，但只有 4 件满足动态投掷；在相同布局提前补偿后为 11/12。关键观测是脱手位置、自由飞行和最终落稳。[实测摘要](../results/franka_tabletop_sorting_20261202.json) |
| 与玩家对打时，Franka 每一分学什么？ | [空气曲棍球视觉对战](FRANKA_AIR_HOCKEY.md)。WASD 控制橙拍，Enter 发球，开局可用 F 让 Franka 先发。 | 完成且选过打法的计分球更新本地选招偏好；贴边解围、拍后绕行由控制逻辑实现。拍后救球在 8 个相同预设来球中由 0/8 升至 6/8。这是受控救球测试，真人胜率要读人机对局记录。[拍后救球对照](../results/hockey_rear_rescue_20261201.json) |
| 怎样检查力控、寻边或装配接触？ | [精细操作入口与命令](EXPERIMENT_CATALOG_20261201.md)，可做样品盒入槽、探头扫描和触觉寻边。 | 盒子在三个偏转角均入槽；弹性探头恒力扫描 3/3 通过，两次刚性对照均失败。寻边从原配置 0/3 到单点标定后 3 个新条件全过。[14 组数据](../results/case_catalog_20261201/precision.json) |
| 规划出来的路线，铺完的缆也能合格吗？ | [单沟与四种海底](CABLE_LAY_20261201.md)、[随机礁与行走试验](REEF_RESEARCH_20261201.md)。 | 单沟调整放缆速度和导缆口高度后悬空段由 10.89 m 降至 0 m。随机礁留出路线 30/30 通过，但实际放缆的两例都低于 1.5 m 最小弯曲半径。[随机礁逐例结果](../results/case_catalog_20261201/reef_research.json) |

### 倒水实验中最容易混淆的两点

- **mL 的测法。** 试管预握倒水以求解器中的粒子身份、位置、质量和密度计算杯内新增水量；同时区分留在试管、正在空中及洒在外面的水。手腕力矩或称重传感器没有参与这套控制。40 mL 手动演示的 `POST_CHECK_FRAMES` 默认为 0；历史正式验收在回位后还观察 120 帧（2 个仿真秒）查晚滴。本机可在 **Window → Script Editor** 打开 SDK 根目录的 `robot_target_volume_40ml.py` 后点 Run。使用仓库版时，先将 `ISAAC_FLUID_PROJECT_ROOT` 指向备齐原协议、权重和缓存的项目根目录。报告中的完整动作时长和额外观察时长要分开读。[40 mL GUI 验收](DISPENSING_20261130.md)
- **训练预算与任务难度。** 90 回合完整搜索只调整了停止参数，推荐策略与基准的测试平均绝对误差相同，均为 0.137 mL。后来的 5 秒固定嘴 V4 完成 78 次执行，两组在 18 次配对测试中都按时回位、零洒水，但候选的 9 个条件没有一个进入 ±0.2 mL。20 mL 条件式二次补水在 ±0.5 mL 条件下把通过数从 8/10 提到 10/10；另一个面向 20–40 mL 的响应模型，在 ±0.1% 的 10 个新条件中均未达剂量门槛，后续 54 例留出测试没有启动。复习时先写清容差用 **mL** 还是 **%**。[90 回合](AI_TRAINING_FULL_20261122.md) · [5 秒对照](PIVOT_V4_20261122.md) · [20 mL 补水](RETRY20_20261128.md) · [任意目标的边界](ADAPTIVE_RESPONSE_V12_20261127.md)

## 常用的四种复现操作

以下命令都从**仓库根目录**运行，沿用上面设置的 `ISAAC_SIM_ROOT`。按需要任选一条。

| 目的 | PowerShell 命令 | 会发生什么 |
| --- | --- | --- |
| 复测固定视觉课程 | `.\training_lab\cup_handling\train_visual_cups.bat` | 依次运行定位、重抓、传送带选杯，复用课程预设种子并写新目录。适合修改代码前后做回归比较。 |
| 在线下训练新随机订单 | `.\training_lab\cup_handling\train_random_cups.bat --rounds 3` | 做三轮新订单。用 `--continuous` 可持续运行；在另一个同目录终端用同一 BAT 加 `--stop`，当前轮结束后退出。候选需通过同布局对照才会被采用。 |
| 重现五杯或分拣演示 | `.\training_lab\cup_handling\train_random_cups.bat --demo --count 5 --seed 9823`<br>`.\training_lab\tabletop_sorting\play_tabletop_sorting.bat --seed 8240701` | 第一条重现五杯布局；第二条演示六件物品分类。分拣要重新训练可运行同目录的 `train_tabletop_sorting.bat`，新模型保存在该轮输出中。 |
| 切换到互动对战 | `.\training_lab\air_hockey\play_franka_air_hockey_vision.bat` | 开启本地计分和选招；加 `--no-record` 可体验固定策略。近期对局看运行项目下的 `droplet_out/franka_air_hockey/human_sessions/<会话>/points.jsonl`。 |

水冠使用 Kit 图形入口。在仓库根目录运行下面两行，打开面板后切换三种显示模式。若要看精密 V2，把第一行的值改成 `precision`，再启动一次。[启动器支持的全部模式](../launch.py)

```powershell
$env:ISAAC_FLUID_DEMO = 'milkcrown-view'
& "$env:ISAAC_SIM_ROOT\isaac-sim.bat" --exec "$PWD\launch.py"
```

## 从一轮记录还原训练结论

以三杯独立方向首轮为例，先读 `protocol.json` 看难度，再读 `freeze.json` 确认候选参数已经固定，最后读 `reviewed.json` 看同初态的对照。下面只读取现有文件。

```powershell
$round = Join-Path $env:ISAAC_SIM_ROOT 'training_lab\runs\cup_handling\independent_directions\round_000001'
$r = Get-Content (Join-Path $round 'reviewed.json') -Raw | ConvertFrom-Json
$r.groups.test | ConvertTo-Json -Depth 3
$r.promoted
```

这一轮有 **25 个布局、50 次物理执行**：10 个训练布局各跑一次，5 个验证布局各跑两种策略，10 个独立测试布局各跑三种策略。同单三杯的偏差等大、方向两两至少相隔 60°。整单合格要三杯都双指搬运、落在各自目标格 8 mm 内并稳定，全程采样无倒杯。

| 10 个独立测试布局 | 仅接触后重抓 | 原三杯纠偏 | 新拟合纠偏 |
| --- | ---: | ---: | ---: |
| 整单通过 | 3/10 | 10/10 | 10/10 |
| 出现倒杯的订单 | 6 | 0 | 0 |
| 实际触发抓前纠偏后的平均水平偏差 | — | 2.37 mm | 4.80 mm |

两套视觉策略各有 24 次实际纠偏，全部朝对应杯心移动。新模型训练完成，整单成绩打平，`promoted` 为 `false`，演示继续使用原策略。复习时先看整单通过、倒杯和重抓，再看偏差是否真的缩小。[实测图](images/franka_three_cup_directions.png) · [仓库精选摘要](../results/franka_three_cup_directions_20261202.json)

**本机往期记录怎么找。** 在 SDK 的 `training_lab/runs/cup_handling/` 下，旧版 `random_orders/` 的前 30 轮均有 `complete.json`。第 30 轮累计 883 次训练样本，其中本轮新增 30 次。候选与第 6 轮原策略在本轮测试均完成 4/5 单，候选出现 1 单倒杯、原策略 0 单，因此保留第 6 轮策略。新版拍照让位策略的后续随机训练写入 `random_orders_clear_view/`，专门的三杯方向训练写入 `independent_directions/`。桌面分拣写入 `training_lab/runs/tabletop_sorting/train_*/`；水滴、倒水和流水线的历史本机结果主要在 `droplet_out/`。先按实验找到目录，再看完成标记和模型指纹。[实验入口索引](EXPERIMENT_SOURCES.md) · [按日期的学习记录](learning_log.md)

还有两处本地记录值得留作复习：

- 桌面分拣的首轮有 `reviewed.json`，额外延迟补偿组通过 11/12。后来的 `train_20261202_104953_820182/summary.json` 记载本轮常规测试 36/36、延迟补偿 12/12；截至整理时该目录没有首轮那样的 `reviewed.json`。两轮的布局不同，应在各自轮内比较延迟与补偿。
- H1 厨房留有一次动作轨迹和场景回放。本机用 Isaac Sim 的 **File → Open** 打开 `droplet_out/h1_kitchen/grasp_001/h1_kitchen_grasp.usdc`。再次采集时，本机 `projects/h1_kitchen/record_rollout.py` 需要 Isaac Lab 环境和显式的 `--checkpoint`。

**以后记新实验时，可以保留这一行：** 代码提交和模型 → 目标与容差 → 随机种子及独立布局数 → 同初态基准和候选各通过几单 → 失败在哪里 → 是否采用候选 → 本地结果目录。BAT 用于启动，Python 用于读控制逻辑，带时间采样的 USDC 或 MP4 用于回看动作。判断技能提升要回到独立实测记录。
