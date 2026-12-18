# Isaac Sim Fluid Lab

液滴撞击、水面渲染与 Franka 试管倒水的学习实验。包含可观察的仿真结果、目标水量反馈控制，以及简短的实验记录。

[按主题查看实验与结果](docs/EXPERIMENT_CATALOG_20261201.md) · [随机礁避障、铺缆与行走的通过和失败记录](docs/REEF_RESEARCH_20261201.md)

用 WASD 控制橙色球拍，与通过相机追踪冰球的 Franka 对打。真人对局在本机更新选招偏好。[观看对战演示](#空气曲棍球对战演示) · [启动游戏与查看测试结果](docs/FRANKA_AIR_HOCKEY.md)

Franka 从桌上抓起六件物体，按形状投进圆筐和方筐。[观看桌面分拣演示](#franka-桌面分拣演示)

Franka 从持续运转的传送带上连续识别、抓取并动态抛投 44 种圆件与棱角件，最新 `rb_turbo_v8c`（高抬升 + 回程提前视觉闭环判稳 + 零均值视觉残差抛投 + C1 连续进近）在六张 44 件独立配对评测单达到 **262/264（99.24%）严格通过、28.64 严格件/仿真分钟**（其中 3 单冻结独立复核 **132/132 满分**），零样本未见 8 形状迁移 **48/48（100%）**，全程 100% 单件抓起、0 接触。[观看连续来料分拣演示](#franka-连续来料分拣) · [实测与进化记录](training_lab/tabletop_sorting/CONVEYOR_SORTING.md#2026-12-09-高抬升回程提前视觉判稳与高速零滞后迭代)

五只彩色空杯如何按单抓取、逐杯落稳，可以跟着[五杯订单实录和复现命令](#franka-五杯订单演示)在本机重播。

Franka 在匀速传送带上连续分装 10 mL。三个独立初态的 12 杯全部进入 ±0.5 mL，最大绝对误差 0.178 mL。另有 8 杯和 12 杯的补水工位测试。[流水线实验与逐杯结果](docs/DISPENSING_20261130.md)

[![Franka 向匀速经过的第一只杯分装，画面同步显示四杯实收量](docs/demos/continuous_001_preview.gif)](docs/demos/continuous_001.mp4)

[观看完整四杯分装（MP4，42 秒）](docs/demos/continuous_001.mp4) · [下载 MP4](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/continuous_001.mp4)

视频按原始仿真时间回放第一轮独立测试（初态 301281）。A1、B1、A2、B2 最终分别收到 9.82、10.10、10.00、10.00 mL，峰值洒出 0 粒。

[40mL粗倒与回倾复验](docs/UPSTREAM40_20261128.md)完成33次实时执行：旧洒2粒初态修为零洒出，十个新初态均通过±0.5mL、24秒完整回位及最多洒1粒要求。平均完整动作由14.39缩为4.95秒；MAE由0.206变为0.270mL，精度没有提高。20/30mL与GUI默认保持原版。

[![Franka 向烧杯定量倒入 40 mL 水并返回预握位置（慢放）](docs/demos/robot_droplet_slow.gif)](docs/demos/robot_droplet_slow.gif)

[40mL首轮组合复验](docs/BALANCED40_20261128.md)完成33次实时执行：固定粗倒24.8°/秒、首轮87.10°，十个新初态的水量均在±0.5mL内，MAE由配对基准0.356降至0.222mL，最慢完整动作14.47秒。但一例在首轮接近前已洒2粒，联合仍9/10，尚未全过、不替换GUI默认；20/30mL未改。

[40mL粗倒减速复验](docs/COARSE40_20261128.md)完成30次实时执行：24.8°/秒消除了原洒2粒案例，但十个新初态仍9/10联合通过，另1例欠0.536mL。候选MAE0.278mL，平均完整动作14.29秒；没有整体胜出或更新默认，20/30mL未改。

[40mL首轮优化](docs/FIRST40_20261128.md)完成28次实时执行：十个新初态的水量全部在±0.5mL内，联合通过9/10；平均误差0.175mL、平均完整动作14.28秒。另1例洒2粒，仍判失败；20/30mL旧版本及GUI默认保持不变。

![Franka 目标水量倒水](docs/images/target-volume-pour.png)

## 实验入口

| 文件 | 内容 |
| --- | --- |
| [训练与演示入口](training_lab/README.md) | 按类别启动空杯搬运、视觉抓取、条件重抓、传送带选杯或空气曲棍球。 |
| `training_lab/cup_handling/play_franka_cup_orders.bat` | Franka 按订单顺序将红、绿、蓝三只空杯直接搬到同色托盘格。[播放与独立测试](projects/franka_cup_orders/README.md) |
| `training_lab/cup_handling/play_franka_cup_cell.bat` | Franka 取空杯、工位定量灌装、夹起满杯摆盘。[运行方法和测试记录](projects/franka_cup_cell/README.md) |
| `droplet_milkcrown_newton_surface.py` | milkcrown 连续水面、透明水材质和桌面切换 |
| `droplet_milkcrown_newton_view.py` | 水冠面板切换 Surface / Particles / Both，保持同一次仿真 |
| `droplet_milkcrown_newton.py` | milkcrown 的隐式 MPM 实现 |
| `robot_testtube_pour.py` | 预握试管→抬起移动→倾倒→扶正；支持实时求解、可选物理缓存回放和 10 秒视频 |
| `robot_target_volume_pour.py` | 手写实时 PBF 反馈基准，选择 20 / 30 / 40 mL 后自动扶正 |
| `robot_target_volume_ai.py` | 支持冻结的 CEM 候选/基准切换，默认使用验证集选定策略 |
| `train_target_volume_policy.py` | 在实时 PBF 中进行 CEM 策略搜索，分开记录训练、验证和独立测试 |
| `train_target_volume_policy_full.py` | 固定 54 训练 + 18 验证 + 18 测试的新种子完整轮，不自动部署 GUI 权重 |
| `robot_target_volume_precision.py` | V2 粗倒、落稳复测与微脉冲补水，保留原基准切换 |
| `train_target_volume_precision.py` | 18 标定 + 12 验证 + 18 独立测试，比较三组预声明精密配置 |
| `train_target_volume_fast.py` | 5秒完整周期的六参数CEM；须本地关节缓存及工程pilot，当前计量验收失败 |
| `train_target_volume_pivot.py` | V4固定嘴六参数CEM研究归档；78回合完成但计量失败，保留原SHA绑定，不是开箱重跑入口 |
| `projects/cable_lay_gully/` | 海底单沟与四种工况的铺缆。H1 为运动学摆姿，不是学习策略。[记录](docs/CABLE_LAY_20261201.md) |

机器人使用预握试管与 IK 运动学控制，液体由求解器计算。原 AI 入口搜索三个停止反馈参数，quick/full 候选均未胜过基准；V2 另用手写粗到细控制与三组有限参数标定，精度提升伴随更长动作时间。两者都不是 PPO、神经网络或六关节端到端控制。没有模拟摩擦抓持、液体反力或力矩反馈。mL 来自固定粒子质量与密度，尚未校准为真实定量实验。

最新[30/40mL条件式扩展](docs/RETRY3040_20261128.md)完成8次开发和40次新初态配对测试：30mL两组均10/10，40mL均9/10；平均绝对误差0.130/0.378mL，平均完整动作12.83/14.37秒，最大洒出0/1粒。40mL一例收到40.527297mL，仍判失败。实际第二轮执行数为0，两组水量/物理时长一致；没有测试选模，不升级默认或声称任意水量通过。

[20mL条件式第二次补水](docs/RETRY20_20261128.md)完成1次已见欠量复访及10个新初态的20次配对测试：±0.5mL由单次策略8/10提升至10/10，MAE由0.242降至0.111mL，平均完整动作13.45秒、最慢19.50秒、全部零洒出。仅两例触发第二周期，其余水量/耗时不变；原严格±0.1%仍1/10，旧实现和结果保留。

此前[20mL落稳补水课程](docs/REFINE20_20261128.md)完成23次实时执行：同初态测试MAE由0.742降至0.165mL，平均完整动作11.95秒、零洒出；±0.5mL为4/5，保留欠量失败记录。

[固定20mL、±1mL入门课程](docs/EASY20_20261128.md)：完成6次标定、4次验证、10次成对测试；两组各5/5通过，MAE0.754mL、平均完整动作4.61秒、洒出0粒。候选与原基准相同，无学习提升。这是独立宽容差任务，不替代原±0.1%验收，也未更新GUI默认。

[自适应倒水方法](docs/ADAPTIVE_POURING_STRATEGY.md)已进入[V12真实响应学习](docs/ADAPTIVE_RESPONSE_V12_20261127.md)：完成60次采集和局部响应模型拟合；新种子10例目标倒水均未过严格剂量门槛，预留54例范围测试未启动，不更新GUI默认。模型验证仅11/18周期获得预测，追加12例粗倒前段标定也未形成新的精密策略，不能据此宣称任意mL成功。

2026-11-27的[细粒子 V9 独立实验](docs/FINE_V9_20261127.md)已完成42回合并通过记录审计，但未过24秒、严格±0.1%、最多洒1粒的联合验收。候选/基准测试均仅2/9达标，整体MAE为0.282353/0.252196mL；验证保留基准，没有更新GUI默认，也未证明任意水量泛化。

同日补录[11月23–24日开发试点](docs/DEVELOPMENT_PILOTS_20261124.md)：21组、192条案例及3次截断尝试，失败与来源缺口均保留。另附[19份源码/笔记/依赖参考](research/timed_correction_development_20261124/README.md)，这是当前代码捕获，不能补证旧试点实际源码，不是开箱入口或GUI默认。

## 动画演示

### 液滴撞击与水冠

对应 [`droplet_milkcrown_newton_surface.py`](droplet_milkcrown_newton_surface.py)，预览来自 `milkcrown_1121.mp4`。

[![液滴落入水面并形成水冠](docs/demos/milkcrown_1121.gif)](docs/demos/milkcrown_1121.gif)

运行 `droplet_milkcrown_newton_view.py` 可打开 **Milk crown view** 面板：**Surface** 显示连续液面、**Particles** 显示粒子球、**Both** 叠加两者（默认）。切换只改变绘制，不重置液滴或求解器；Play / Pause / Stop 控制播放、暂停和复位。首次启动仍需编译表面重建，切换其他示例前请关闭此面板。

### Franka 试管倒水

对应 [`robot_testtube_pour.py`](robot_testtube_pour.py)，预览来自 `bot_pour_overview.mp4`：预握试管、移动、倾倒并扶正。

[![Franka 机械臂使用试管向烧杯倒水的全景动画](docs/demos/bot_pour_overview.gif)](docs/demos/bot_pour_overview.gif)

## 环境与启动

本次验证环境：Windows、NVIDIA RTX 4090、Isaac Sim **6.2.0-rc.14**、SDK 自带 Python 3.12 与 Newton/Warp。使用 SDK 配套依赖；本项目不附带 Isaac Sim 安装程序，也不通过普通 `pip install` 替换其物理引擎。

在 PowerShell 中设置安装目录，进入本仓库后运行：

```powershell
$env:ISAAC_SIM_ROOT = "C:\omninverse"
& "$env:ISAAC_SIM_ROOT\isaac-sim.bat" --exec "$PWD\launch.py"
```

如果 Isaac Sim 已经打开，在 Window → Script Editor 中运行以下代码。把 `project` 换成仓库的实际路径，以便 Script Editor 的临时缓冲也能正确找到项目：

```python
from pathlib import Path
import sys

project = Path(r"D:\projects\isaac-sim-fluid-lab")
sys.path.insert(0, str(project))
script = project / "robot_target_volume_pour.py"
exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"),
     {"__name__": "__main__", "__file__": str(script)})
```

初始化后，在 **Target volume pouring** 面板选择 **20 / 30 / 40 mL → Play**。Pause 暂停，Reset 复位，Test 20 / 30 / 40 mL 可重新验证三项。文件顶部 `TARGET_VOLUME_ML` 设置初始目标。

`launch.py` 默认启动目标水量基准；环境变量 `ISAAC_FLUID_DEMO` 还可设为 `precision`、`ai`、`pour`、`milkcrown`、`milkcrown-view` 或 `bake-cache`。`milkcrown-view` 打开水冠三模式面板，`milkcrown` 保留原连续液面入口。`precision` 使用新的 V2 检查点，面板可切换原基准；`ai` 使用旧 CEM 检查点。启动器会先添加仓库导入路径，避免 Kit 的工作目录与项目目录不同。

## 学习策略与水量显示

目标水量面板默认使用蓝色水流，支持 **Blue water / Clear water** 切换。稀疏水滴以实时求解器的实际空中粒子中心显示，直径为一个粒间距，仅用于观察。新增入杯量、误差、空中余流和流速由仿真粒子测量；目标/实际量导线仅辅助观察等效静态液位，不从透明画面估算 mL。

![2026-11-21 实时求解得到的蓝色下落水滴](docs/images/ai_visible_flow.png)

### 2026-11-23：12 秒补水（6/9 进入 ±0.2 mL）

10 秒试点没有同时回家并对准，截止放到 **12 秒**。补水/不补水在九个新种子上的 MAE 为 **0.298069 / 1.030125 mL**，±0.2 mL 为 **6/9 对 3/9**。30 mL 三例都在带内，40 mL 从少 2.2 mL 补到接近，20 mL 仍有粗倒超量。平均动作 6.71 秒。精密 V2 仍是全部留出条件都进 ±0.1 mL 的结果。未部署新 GUI 默认。见[逐目标](docs/CORRECTION_12S_20261123.md)、[精选摘要](results/correction_12s_20261123.json)。

### 2026-11-23：剂量窗口续训（计量未通过）

完成 **6次试点 + 72训练 + 12验证 + 18测试，共108次实时执行**。搜索停在手定中心 26.2°/s、提前 9.5mL。候选/上一轮候选在九个新种子上的MAE为 **0.949403 / 2.737444mL**，±0.2mL 为 **2/9 对 0/9**。30mL接近目标，20mL仍多倒，40mL仍少约2mL。未部署新GUI默认。见[逐目标与方法边界](docs/DOSE_WINDOW_V7_20261123.md)、[精选摘要](results/dose_window_v7_20261123.json)。

### 2026-11-23：剂量窗口（计量未通过）

完成 **6次否决试点 + 48训练 + 12验证 + 18测试，共84次实时执行**。被否决的40°/s试点不是基准。候选/搜索中心在九个新种子上的MAE为 **2.746972 / 4.733514mL**，双方±0.2mL均 **0/9**，九例全部超量。动作在5秒内回家，第7秒无新增入杯量；未部署新GUI默认。见[逐目标与方法边界](docs/DOSE_WINDOW_20261123.md)、[精选摘要](results/dose_window_20261123.json)。测试种子与V4不同，不能直接和V4的欠量误差比较。

### 2026-11-22：固定嘴 V4（计量未通过）

完成 **48训练 + 12验证 + 18测试，共78次实时执行**。候选/初始V4基准在九个同种子条件下，MAE **1.726319 / 3.570736mL**；候选九例全欠量，双方±0.2mL均 **0/9**。18次测试均5秒内完整回家、零spill且第7秒无晚滴，仍不能称定量任务成功；未部署新GUI默认。见[六行逐目标与方法边界](docs/PIVOT_V4_20261122.md)、[保留全部78例的精选摘要](results/pivot_v4_20261122.json)。这是保留原SHA绑定的失败研究归档，不是开箱重跑入口。

V5评分已用于2026-11-23的剂量窗口，没有用来重选V4。规则仍是：每case误差≤0.2mL、全部标签零spill、完整回家含稳定≤5s才可行，全组可行才比速度；有效但不可行先比水量误差、再spill。没有额外MAE≤0.1要求。

### 2026-11-22：五秒 V3（计量未通过）

完成 **108训练 + 12验证 + 18测试，共138次实时执行**；所有动作在5物理秒内返回并稳定。候选/初始V3基准测试MAE **7.557319 / 8.730417 mL**，两者 ±0.2 mL 均 **0/9**；候选九例全部欠量，40 mL 明显更差。后续观察至第7秒无新增受水量，失败主要是计量误差与已有溢出，未部署新GUI默认。见[六行逐目标报告与真实曲线](docs/FAST_V3_20261122.md)、[完整精选配对与SHA](results/fast_v3_20261122.json)。

### 2026-11-22：精密 V2

完成 **18 标定 + 12 验证 + 18 测试，共 48 次实时执行**。九个同初态配对测试条件下，V2 / 原基准 MAE 为 **0.034208 / 0.141264 mL**，最大绝对误差 **0.063125 / 0.340625 mL**；V2 9/9 在 ±0.1 mL 内。平均物理动作时间 **51.04 / 18.91 秒**，更准但更慢。本轮是手工粗倒、落稳复测和微脉冲控制的有限标定，不是 CEM 或神经策略训练。详见[逐目标误差、耗时及 GUI 复验](docs/PRECISION_V2_20261122.md)与[精选数据](results/precision_v2_20261122.json)；旧 quick/full 结果与权重保留。

### 2026-11-22：完整预算轮

完成 **54 个训练、18 个验证、18 个测试回合，共 90 次实时执行**，约 68.2 分钟。三代搜索的最佳参数仍等于初始基准，候选与推荐均为 `is_trained=false`，未找到精度提升。三个新测试种子、九个条件下，候选/基准 MAE 均为 **0.136764 mL**，最大误差 **0.320375 mL**，±0.2 / ±0.5 mL 分别为 **7/9、9/9**。

54 次训练仅复用三个固定初态条件；完整轮与 quick 轮测试种子不同，不能直接按两轮 MAE 判断提升或退步。旧权重与结果保留，新轮权重版本化保存且未自动部署。另做三次 GUI nominal 检查，物理集成均通过；40 mL 误差 −0.254875 mL，未达到现有 ±0.25 mL，精度检查为 2/3 通过。这三次不计入 90 次批量。详见[三代曲线与精简报告](docs/AI_TRAINING_FULL_20261122.md)、[精选逐条件结果](results/ai_training_full_20261122.json)。

### 2026-11-21：快速轮

首轮完成 **18 个训练、6 个验证、18 个测试回合，共 42 次实时液体运行**。测试包含原 12 回合和追加 6 回合候选审计，只有 2 个测试种子、6 个目标×种子条件。独立测试 MAE：默认/基准 **0.082375 mL**，真正训练候选 **0.169313 mL**，未显示改进；两者均有 5/6 条件落在 ±0.2 mL 内。

训练使用原始 1/60 s 物理时间，六次压力迭代，全部回合粒子及实际质量守恒。模型先冻结再测试，追加审计不改变验证集的默认选择。详见[简短结果与真实两代曲线](docs/AI_TRAINING_RESULTS.md)、[精选数据与冻结 SHA](results/ai_training.json)和[复现说明](assets/robot_testtube_pour/AI_TRAINING.md)。

另完成原始逐步调度的三个 GUI 候选 nominal 验证和水流显示检查；它们不计入 42 次批量执行，也不是留出测试。显示的 36 个水滴与实际空中粒子一致，切换蓝水/清水时位置、速度、质量和物理时间完全不变。GUI 默认原始逐步调度；CUDA graph 仅为批量可选加速，需在指定环境验证等价，不能将 headless 等价视为与表面重建交织稳定。10 秒展示视频的时间映射不参与训练。

## 原场景基准结果

以下为原手写反馈基准在同一初始场景的三次 Isaac Sim 实时物理测试；并非新学习策略成绩或跨场景成功率统计。

| 目标 | 最终入杯 | 误差 | 仿真时长 |
| --- | ---: | ---: | ---: |
| 20 mL | 19.936875 mL | −0.063125 mL | 17.82 s |
| 30 mL | 29.755250 mL | −0.244750 mL | 18.85 s |
| 40 mL | 39.745125 mL | −0.254875 mL | 20.02 s |

三次均自动扶正，未检测到洒水；5330 个粒子及总质量不变，复位位置误差为 0。控制器依据已入杯量、预计落杯的空中余流及流速判断停止时机。摘要见 [results/target_volume.json](results/target_volume.json)。

## 缓存、桌面与视频

- 发布版默认 `LIQUID_MODE="simulate"`，直接实时求解。`replay` 需要先生成可选的 `pour_cache.npz`，它不进入 Git 历史。
- 在 Isaac Sim Script Editor 中用上面的加载方式运行 `tools/bake_pour_cache.py`，可重新计算完整物理轨迹并验证、保存缓存；随后把旧倒水入口设为 `LIQUID_MODE="replay"`。
- 回放面板的 **Export 10s MP4** 输出 300 帧、30 FPS、1280×720；需要本机 FFmpeg/FFprobe。视频编码验证后自动清理临时 PNG。
- 默认 `TABLE_STYLE="white_matte"`，不要求下载贴图。`textures/table_options/sources.json` 记录可选桌面贴图的来源及校验和，准备工具见 `tools/prepare_assets.py --help`。
- Franka 转换模型在首次运行时从 SDK 自带 URDF 生成，保存到本地缓存目录。

实时求解的墙钟耗时取决于硬件，面板秒数为仿真时间。回放/视频的剪辑加速不改变训练数据的物理源时间。

## 学习记录与维护

- [简短学习记录](docs/learning_log.md)
- [发布范围与日常更新](docs/PUBLISHING.md)
- [外部依赖与资源来源](THIRD_PARTY_NOTICES.md)

普通 Python 可运行 `python tools/check_release.py` 做源码语法、发布范围与结果摘要检查；它不代替 Isaac Sim GPU 运行验证。

## 空气曲棍球对战演示

| 玩家视角 | 连续对打 · 点击动画观看 MP4 |
| :---: | :---: |
| <img src="docs/images/franka_air_hockey_player_view.png" width="310" alt="橙色玩家球拍、黄色冰球和蓝色 Franka 球拍"> | <a href="docs/demos/franka_air_hockey_match.mp4"><img src="docs/demos/franka_air_hockey_match_preview.gif" width="540" alt="橙色球拍发球，Franka 接球；侧栏同步显示 WASD 输入和双方触球次数"></a> |

这 11 秒来自同一分。脚本模拟玩家的 WASD 操作，橙色球拍先发球，Franka 通过顶视相机追踪黄色冰球。亮起的键对应当时的输入，两侧数字是本分各自的触球次数。

[下载 MP4（11 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/franka_air_hockey_match.mp4) · [在 Isaac Sim 里和 Franka 对打](docs/FRANKA_AIR_HOCKEY.md)

## Franka 桌面分拣演示

| 抓取视角 | 六件分筐 · 点击动画观看 MP4 |
| :---: | :---: |
| <img src="docs/images/franka_tabletop_sorting_view.jpg" width="310" alt="Franka 夹起绿色球形物体，准备投向蓝色圆筐"> | <a href="docs/demos/franka_tabletop_sorting.mp4"><img src="docs/demos/franka_tabletop_sorting_preview.gif" width="540" alt="Franka 依次抓起六件物体，松爪投向圆筐或方筐，侧栏随实际落稳更新计数"></a> |

顶视 RGB 相机按轮廓识别物体。Franka 用双指夹起物体，向前挥动并在筐沿前松手。侧栏在物体进入目标筐并连续落稳 0.3 秒后计数。这一桌最终是 **圆筐 2 件，方筐 4 件**。

原始动作耗时 29.1 仿真秒，成片约 21 秒。搬运段加速，松爪瞬间以 0.6 倍速展示。运行 `play_tabletop_sorting.bat --seed 8240701` 可复现本桌布局。

[下载 MP4（720p，约 21 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/franka_tabletop_sorting.mp4) · [本机播放、训练与验收条件](training_lab/tabletop_sorting/README.md)

## Franka 五杯订单演示

| 五杯归位 | 同一单的抓取与摆放 · 点击动画观看 MP4 |
| :---: | :---: |
| <img src="docs/images/franka_cup_orders_view.jpg" width="310" alt="五只空杯已依颜色摆在对应的托盘格上"> | <a href="docs/demos/franka_cup_orders.mp4"><img src="docs/demos/franka_cup_orders_preview.gif" width="540" alt="Franka 依次搬运黄、红、蓝、紫、绿杯，侧栏在搬运和落稳检查通过后逐杯计数"></a> |

顶视相机定位杯心，Franka 用两指抓起空杯，按 **黄 → 红 → 蓝 → 紫 → 绿** 的订单顺序搬到同色格。种子 `9823` 的本单实测 **5/5 杯放稳、0 只倾倒**。原始动作 43.27 仿真秒，成片约 23 秒，动作以 2 倍速播放，片尾停留 1 秒。

在 `training_lab/cup_handling` 打开 PowerShell，即可复现录像中的布局和模型，或继续训练。

| 复现这五杯 | 用新订单训练三轮 |
| --- | --- |
| `.\train_random_cups.bat --demo --count 5 --seed 9823 --checkpoint .\vision_training\models\edge_recovery_champion.json` | `.\train_random_cups.bat --rounds 3` |

[下载 MP4（720p）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/franka_cup_orders.mp4) · [图解复现、持续训练与模型验收](docs/ISAAC_SIM_STUDY_GUIDE.md#复现五杯订单与继续训练)

## Franka 连续来料分拣

| 传送带工位 | 八件连续抓投 · 点击动画观看 MP4 |
| :---: | :---: |
| <img src="docs/images/franka_conveyor_shapes_view.jpg" width="310" alt="Franka 面前的来料输送带、圆筐和方筐"> | <a href="docs/demos/franka_conveyor_shapes.mp4"><img src="docs/demos/franka_conveyor_shapes_preview.gif" width="540" alt="Franka 完成八件连续抓投，圆筐和方筐各收四件"></a> |

Franka 从传送带上逐件抓取，用顶视 RGB-D 相机区分圆件与带棱角的工件，配合筐顶深度相机二维选点、回程提前视觉闭环判稳、零均值视觉残差抛投与 C1 连续 Hermite 样条轨迹。**这张八件订单全部通过严格抓投，圆筐 4 件、方筐 4 件，收单时全部留在正确筐内，0 次回程接触。**

第六件大切角板以原速展示。它在方筐前沿外脱离夹爪，腾空 17 帧（84.97 mm）后落稳。同一固定种子 `87216402` 的整单耗时由 12 月 4 日 `brisk` 版的 `38.38` 仿真秒、12 月 8 日 `v8a` 版的 `25.88` 仿真秒进一步缩至 **21.58 仿真秒**（较初版提速 **+77.8%**），成片约 13 秒，全景以 2 倍速播放。演示采用最新升级的默认策略 `rb_turbo_v8c`（六张 44 件独立配对评测单合计 **262/264 = 99.24% 严格通过、28.64 严格件/仿真分钟**，冻结 3 单复核 **132/132 满分**，零样本未见 8 形状迁移 **48/48 = 100%**，全程 100% 单件抓起、0 接触）。

[下载 MP4（720p）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/franka_conveyor_shapes.mp4) · [查看八件的验收记录](results/conveyor_demo_20261209.json) · [28.6+ 件/仿真分钟与零样本迁移评测](training_lab/tabletop_sorting/CONVEYOR_SORTING.md#2026-12-09-高抬升回程提前视觉判稳与高速零滞后迭代) · [最新学习记录](docs/learning_log.md#2026-12-09-连续来料高抬升回程提前视觉判稳与高速零滞后升级286-件仿真分钟复核-132132)

<a id="h1-把碗放进碗槽"></a>

## H1 抓碗与放槽

| 夹住碗壁，离开桌面 | 从抓取到松手 · 点击动画观看 MP4 |
| :---: | :---: |
| <img src="docs/images/h1_bowl_slot_view.jpg" width="310" alt="H1 的右手从外侧夹住橙色碗，碗底离开桌面"> | <a href="docs/demos/h1_bowl_slot.mp4"><img src="docs/demos/h1_bowl_slot_preview.gif" width="540" alt="H1 夹起碗，越过隔板，等绿色槽垫承重后松手撤回"></a> |

看右下角的碗底高度。H1 用右手从两侧夹起碗，碗底最高离桌约 **113 mm**。绿色槽垫接住碗后，手指张开，碗底停在离桌 **32 mm** 的位置。视频来自第二批的 9 号工位，按仿真记录渲染，四个镜头展示同一次动作，0.8 倍速播放。

**两批新碗位共 119/120 次通过（99.17%）**。120 次都完成承重抬升、搬运、落槽和松手。额外检查可见网格时，有一次撤手的重叠估计超过 1 mm，保守计为未通过。视频所在的第二批为 **60/60**。测试使用同一款碗，起点在两个水平方向各随机偏移 ±12 mm，H1 双腿固定。

[下载 MP4（约 10 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_bowl_slot.mp4) · [训练方法与配对结果](docs/learning_log.md#h1-exterior-grip-dec15) · [验收摘要](results/h1_exterior_grip_20261215.json) · [旧版穿模复核](docs/learning_log.md#h1-bowl-slot-dec15)

<a id="h1-多排并行抓碗"></a>

### 多台并行抓碗（24 机多排 PPO 展示）

| 24 台并行入槽终帧 | 4 排 × 6 列同步抓碗入槽 · 点击动画观看 1080p MP4 |
| :---: | :---: |
| <img src="docs/images/h1_bowl_multirow_view.jpg" width="310" alt="4 排 6 列共 24 台 Unitree H1 完成纯物理抓碗并直立放进绿色碗槽"> | <a href="docs/demos/h1_bowl_multirow.mp4"><img src="docs/demos/h1_bowl_multirow_preview.gif" width="540" alt="24 台并行 Unitree H1 同步俯抓白碗、越过隔板并直立放入绿色碗槽"></a> |

本段为大规模多排并行 PPO（512–1,024 环境，俯抓掌内包夹 + 动态提前松手 + 入槽靶心奖励 + 自模仿蒸馏 SIL）的代表性多机同场实录：**4 排 × 6 列共 24 台 H1** 在 `±12 mm` 随机碗位下同步完成抓取与放槽，片中 **24/24 举升并运抵槽口、22/24（91.7%）严格直立入槽**（入槽均值 XY 误差 `15.9 mm`、落地倾角 `0.0°`、固定设施最大穿模 `0.00 mm`）。同策略在冻结 60 个随机碗位达 **60/60（100.0%）** 严格直立入槽，512 碗大规模未见评测达 **478/512（93.4%）**（续训 200 轮进一步升至 **480/512 = 93.8%**）。*注：该组采用 MuJoCo-Warp 默认接触刚度（`ke=2,500 N/m`），指尖捏合阶段存在约 `2.79 mm` 弹性压缩，固定设施穿模为 `0.00 mm`。*

[下载 MP4（1080p，8 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_bowl_multirow.mp4) · [多排 PPO 审计汇总](results/h1_bowl_slot_20261214.json) · [迭代记录](docs/learning_log.md#h1-bowl-slot-dec14)

<a id="h1-千台级并行抓碗"></a>

### 千台级并行抓碗（900 台 30×30 · 由远到近）

| 千台级训练阵列 | 30×30 方阵 · 远景切入近景看动作 |
| :---: | :---: |
| <img src="docs/images/h1_bowl_dense_view.jpg" width="310" alt="900 台 Unitree H1 排成 30×30 方阵同时抓碗"> | <a href="docs/demos/h1_bowl_dense.mp4"><img src="docs/demos/h1_bowl_dense_preview.gif" width="540" alt="900 台 H1 由远到近：方阵全景后切入近景抓碗动作"></a> |

当前 SuperMimic 抓碗续训以 **1536** 个并行环境跑大规模阵列。首页这段用同一套最优权重渲 **900 台（30×30 均匀方阵）**：先远景看千台规模，再淡入近景看清抓碗动作；近景里交错了 SuperMimic 与两套 Peak PPO 权重，各台相位不同。

[下载 MP4（1080p）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_bowl_dense.mp4) · [验收摘要](results/h1_bowl_dense_20261218.json) · [学习记录](docs/learning_log.md#h1-bowl-dense-dec18)

<a id="h1-双手托箱"></a>

### 新例子：双手托箱

| 托起纸箱 | 多台并行 · 点击动画观看 MP4 |
| :---: | :---: |
| <img src="docs/images/h1_box_carry_view.jpg" width="310" alt="多台 Unitree H1 双手从下方托住纸箱"> | <a href="docs/demos/h1_box_carry.mp4"><img src="docs/demos/h1_box_carry_preview.gif" width="540" alt="六台 H1 双手托起纸箱，箱子离开窄支撑"></a> |

Unitree H1 用双手从下方托住自由刚体纸箱。箱子先压在中间一条窄支撑上，双手从两侧悬空处伸入箱底，再竖直上托；托住后中间支撑降下，箱子只压在手上。箱子约 0.03 kg，接触摩擦提高，食指和中指弯起挡在箱沿。腿保持站立。

60 台并行录制时，**59/60（98.3%）** 在片段内完成托住（双手在箱底下方，箱子抬离支撑并保持）。训练中 `Episode_Termination/lifted` 多次达到 **99%–100%**，最优检查点为 `model_300`（本地均值约 **98.7%**）。本段首页影片用该检查点做 6 台同场回放，约 4 秒，片段末尾 6/6 托住。箱子位姿不写死，靠接触承重。[验收摘要](results/h1_box_carry_20261211.json) · [学习记录](docs/learning_log.md#h1-box-carry-dec11)

[下载 MP4（1080p）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_box_carry.mp4)

<details>
<summary>查看此前 96 台抓碗训练的结果及验收口径</summary>

针对旧版单机演示存在的**台板穿骨盆/大腿、手部穿台板 `20 mm`、物理步内直接覆写关节/碗姿态**以及前期 24 机 CEM 接触搜索 `0/24` 提碗入槽问题，重构为 **Isaac Lab 3.0 + MuJoCo-Warp 真实接触物理（240 Hz 物理 / 30 Hz 控制，椭圆摩擦锥 `impratio=20`，0 运动学瞬移，纯 PD 关节驱动）**，并在 **6 排 × 16 台 = 96 台 Unitree H1 并行矩阵**上完成 400 轮（922 万物理步）RSL-RL PPO 神经残差训练（56 维观测 → `[256, 256, 128]` ELU 网络 → 6 维平滑动作残差，配合垂直悬停下压包夹与重力水平躯干偏航搬运）。

| 版本 / 策略对照 | 仿真方式 | 手部穿台板峰值 | 骨盆距台板间隙 | 碗升高 >80 mm | 搬运到槽 | 末帧直立入槽 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 旧版首页单机专家回放 | 运动学覆写姿态 | `20.0 mm`（托盘 `10.0 mm`） | 穿模（台板切入骨盆） | — | — | 仅运动学演示 |
| 2026-12-11 前期 24 机 CEM 接触探索 | 纯物理接触 | `1.18–6.67 mm` | `+310.0 mm` | `0/24`（最高 `5.32 mm`） | `0/24` | `0/24`（`0.0%`） |
| 新环境零动作纯物理基线（3 独立未见种子） | 纯物理接触 | `0.00 mm` | `+310.0 mm` | `287/288`（`99.7%`） | `216/288`（`75.0%`） | `31/288`（`10.8%`） |
| **96 机多排 PPO 冻结策略（同 3 未见种子）** | **纯物理接触** | **`0.00 mm`**（远挡板单帧 `0.17 mm`） | **`+310.0 mm`** | **`288/288`（`100.0%`）** | **`284/288`（`98.6%`）** | **`196/288`（`68.1%`，+6.3×）** |

此前的网格检查覆盖了右手与台板、托盘、绿槽及两块挡板。在 24 台、每台 240 帧的记录中，远挡板的最大重叠为 0.17 mm，其余四个固定物体为 0 mm。表中的入槽数按碗的位置、朝向和速度统计。手与碗壁之间的重叠在新的 60 台实验中单独检查。

[历史审计汇总](results/h1_kitchen_multi_row_ppo_20261211.json) · [96 台训练记录](docs/learning_log.md#h1-multi-row-ppo-dec11) · [前期接触排查](docs/learning_log.md#h1-contact-dec11) · [旧版训练归档](docs/learning_log.md#2026-12-09-h1-把碗放进绿色碗槽)

</details>

<a id="h1-多物体通用世界模型"></a>

### 探索：H1 纯 3D 点云多物体通用世界模型（全程持握至触桌 · 零样本泛化）

| 4 类物体在手实接触搬运（含零样本未见瓶子） | 全程持握触桌轻放 + 16 机零样本阵列 · 点击观看 1080p MP4 |
| :---: | :---: |
| <img src="docs/images/h1_world_model_view.jpg" width="310" alt="同一套纯 3D 点云策略在空中真实紧握搬运杯子、方盒、白碗与零样本未见青色瓶子"> | <a href="docs/demos/h1_world_model.mp4"><img src="docs/demos/h1_world_model_preview.gif" width="540" alt="H1 使用纯 3D 点云 PointNet 世界模型全程持握至触桌轻放杯子、方盒、白碗、零样本未见瓶子及 16 机并行阵列"></a> |

针对「换一种物体就必须重新写环境与重训」的局限，本组探索构建了基于 **PointNet 3D 表面点云编码器 + 3 头残差集成可微世界模型（Huber 损失 + 认知不确定性惩罚）** 的通用操控框架：运行时**不输入任何特权几何参数（尺寸/质量/摩擦/类别）**，仅从实时带噪 48 点可见表面点云编码 `10-D` 有界隐向量，通过 **512 并行 H1 的混合多物体 Clipped PPO + 按物体均衡精英自模仿（Per-Object Elite SIL）+ 8 步想象 BPTT**，在无槽纯平桌面（任意 `±55 mm` 目标位）联合训练 `bowl / cup / box`，并直接零样本测试未见过的 `bottle / plate`。

为彻底杜绝早期测试中「搬运途中提前松手/空中滑落弹稳」的伪成功，本版引入**右手全指节持续物理接触门禁（`right_hand/.*` 接触力持续 `> 0.04 N` 直至物体底面触桌 `<= 10 mm`，中途任何一帧空中脱手即判失败并重罚）**，并改为全指静置轻张 + 竖直上抬撤手。128 并行环境严苛零脱手确定性评测结果如下：

| 物体 | 划分 | 起手率 (≥55 mm) | 零脱手真接触搬运率 | 零脱手直立落稳率（平桌 ±55 mm） | 落稳 XY 误差 / 倾角 | 8 步世界模型开环误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`cup`** | 训练集 | **100.0% (128/128)** | **97.7% (125/128)** | **7.81% (10/128)** | `20.1 mm / 2.64°` | 17.18 mm / 9.82° |
| **`box`** | 训练集 | **86.7% (111/128)** | 43.8% (56/128) | **5.47% (7/128)** | `26.6 mm / 0.19°` | **9.47 mm / 6.81°** |
| **`bowl`** | 训练集 | 57.8% (74/128) | 42.2% (54/128) | 0.0% *(另一 64 机种子 3.1%)* | `6.1–30.6 mm / 0.00°` | 16.17 mm / 9.69° |
| **`bottle`** | **零样本未见** | **98.4% (126/128)** | **78.9% (101/128)** | **2.34% (3/128)** | `25.2 mm / 3.05°` | 20.66 mm / 10.63° |
| **`plate`** | **零样本未见** | 14.8% (19/128) | 5.5% (7/128) | 0.0% (0/128) | — | 21.08 mm / 17.74° |

*注：本段已替换为**逐帧局部放大复核全程紧握触桌无脱手**的新实录（`cup 26.4 mm / 3.97°`、`box 40.4 mm / 0.03°`、`bowl 30.6 mm / 0.00°`、零样本未见 `bottle 36.6 mm / 1.64°` 及 16 机并行零样本 `bottle`）。平桌无槽直立落稳率及超薄 `plate` 抓取仍在持续迭代中。*

[下载 MP4（1080p，25 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_world_model.mp4) · [5 物体零脱手评测摘要](results/h1_world_model_20261218.json) · [世界模型迭代记录](docs/learning_log.md#h1-world-model-dec18)
