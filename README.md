# Isaac Sim Fluid Lab

Isaac Sim / Newton 上的流体、Franka 操作和 Unitree H1 接触操作实验。首页放可观看的仿真结果、验收数字，以及失败记录入口。

[按主题查看实验与结果](docs/EXPERIMENT_CATALOG_20261201.md) · [学习记录](docs/learning_log.md) · [发布范围](docs/PUBLISHING.md) · [随机礁避障、铺缆与行走](docs/REEF_RESEARCH_20261201.md)

## 演示入口

| 主题 | 看什么 |
| --- | --- |
| [液滴与水冠](#液滴撞击与水冠) | milkcrown 连续水面 |
| [试管倒水 / 定量倒水](#franka-试管倒水) | 预握试管倾倒，以及 20/30/40 mL 反馈控制 |
| [四杯流水线分装](#四杯流水线分装) | 匀速传送带上连续倒 10 mL |
| [空气曲棍球](#空气曲棍球对战演示) | WASD 对打，Franka 用相机追球 |
| [桌面分拣](#franka-桌面分拣演示) | 六件物体按外形投进圆筐或方筐 |
| [五杯订单](#franka-五杯订单演示) | 按颜色把空杯搬到同色格 |
| [连续来料分拣](#franka-连续来料分拣) | 传送带 44 种工件抓取与抛投 |
| [H1 抓碗放槽](#h1-把碗放进碗槽) | [P4–P36 实验笔记](docs/H1_BOWL_EVOLUTION.md) · [防滑与轻碗保护的五轮千例对照](docs/H1_BOWL_EVOLUTION.md#h1-p32-p36) |
| [H1 多排 / 千台](#h1-多排并行抓碗) | 24 台与 900 台并行抓碗 |
| [H1 双手托箱](#h1-双手托箱) | 双手从下方托起自由纸箱 |
| [H1 世界模型](#h1-多物体通用世界模型) | 点云通用策略，零样本未见物体 |

## 用到的方法

这些是各演示背后实际用到的仿真与学习内容。倒水相关入口多数仍是反馈控制或有限参数搜索，不是端到端 PPO。

| 方向 | 用到的知识 |
| --- | --- |
| 液滴、水冠 | Newton 隐式 MPM、粒子与连续液面重建、透明水材质 |
| 定量倒水 | PBF 粒子流体、按粒子质量计 mL、入杯量/空中余流/流速反馈、CEM 停倒参数搜索、粗倒–落稳–微脉冲补水 |
| 空气曲棍球 | 顶视 RGB 追球、直球与侧壁反弹预测、贴边防守与拍后救球规则、本机对局偏好更新 |
| 桌面分拣 | 顶视 RGB 轮廓识别、双指抓取、运动中松手抛投、筐内落稳计时 |
| 五杯订单 | 顶视定位杯心、两指抓取、订单顺序规划、放稳与倾倒检查 |
| 传送带来料 | RGB-D 外形分类、筐顶深度二维选点、视觉闭环判稳、零均值 Ridge 残差抛投、C1 Hermite 样条、多轮进化筛选 |
| H1 抓碗入槽 | Isaac Lab 3 + MuJoCo-Warp 接触、PD 关节驱动、手指外壁接触几何、IK 与重力补偿、群体参数搜索（借鉴 DexPBT）、RSL-RL PPO、自模仿 SIL、入槽靶心奖励 |
| H1 千台阵列 | SuperMimic：并行仿真采集、可微世界模型、短时域想象 BPTT；展示用 30×30 方阵与远近镜头衔接 |
| H1 双手托箱 | 双手从箱底接触承重、延迟撤掉窄支撑、接触摩擦与手指挡沿 |
| H1 世界模型 | PointNet 点云编码、纯点云连续 5-D `GraspPoseNet`、24 类程序化几何族、`WorldModelV2`（状态+全手触觉+奖励+跌落风险+价值联合集成）、在线 5-DOF 风险救援 `mppi_v2` 规划、零特权零样本测试 |

更细的迭代、失败对照和验收口径见 [学习记录](docs/learning_log.md)。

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

机器人倒水使用预握试管与 IK 运动学控制，液体由求解器计算。没有模拟摩擦抓持、液体反力或力矩反馈。mL 来自固定粒子质量与密度，尚未校准为真实定量实验。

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

## 动画演示

### 液滴撞击与水冠

对应 [`droplet_milkcrown_newton_surface.py`](droplet_milkcrown_newton_surface.py)，预览来自 `milkcrown_1121.mp4`。

[![液滴落入水面并形成水冠](docs/demos/milkcrown_1121.gif)](docs/demos/milkcrown_1121.gif)

运行 `droplet_milkcrown_newton_view.py` 可打开 **Milk crown view** 面板：**Surface** 显示连续液面、**Particles** 显示粒子球、**Both** 叠加两者（默认）。切换只改变绘制，不重置液滴或求解器；Play / Pause / Stop 控制播放、暂停和复位。首次启动仍需编译表面重建，切换其他示例前请关闭此面板。

### Franka 试管倒水

对应 [`robot_testtube_pour.py`](robot_testtube_pour.py)，预览来自 `bot_pour_overview.mp4`：预握试管、移动、倾倒并扶正。

[![Franka 机械臂使用试管向烧杯倒水的全景动画](docs/demos/bot_pour_overview.gif)](docs/demos/bot_pour_overview.gif)

### 定量倒水

[![Franka 向烧杯定量倒入 40 mL 水并返回预握位置（慢放）](docs/demos/robot_droplet_slow.gif)](docs/demos/robot_droplet_slow.gif)

![Franka 目标水量倒水](docs/images/target-volume-pour.png)

精密 V2 在九个同初态配对测试里，把 MAE 从 **0.141264 mL** 降到 **0.034208 mL**，9/9 进入 ±0.1 mL，但平均动作从 18.91 秒增至 51.04 秒。40 mL 后续若干轮在 ±0.5 mL 上多次做到 9/10 或 10/10，未全部替换 GUI 默认。失败轮次和条件补水细节见下方折叠记录。

### 四杯流水线分装

Franka 在匀速传送带上连续分装 10 mL。三个独立初态的 12 杯全部进入 ±0.5 mL，最大绝对误差 0.178 mL。另有 8 杯和 12 杯的补水工位测试。[流水线实验与逐杯结果](docs/DISPENSING_20261130.md)

[![Franka 向匀速经过的第一只杯分装，画面同步显示四杯实收量](docs/demos/continuous_001_preview.gif)](docs/demos/continuous_001.mp4)

[观看完整四杯分装（MP4，42 秒）](docs/demos/continuous_001.mp4) · [下载 MP4](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/continuous_001.mp4)

视频按原始仿真时间回放第一轮独立测试（初态 301281）。A1、B1、A2、B2 最终分别收到 9.82、10.10、10.00、10.00 mL，峰值洒出 0 粒。

## 学习策略与水量显示

目标水量面板默认使用蓝色水流，支持 **Blue water / Clear water** 切换。稀疏水滴以实时求解器的实际空中粒子中心显示，直径为一个粒间距，仅用于观察。入杯量、误差、空中余流和流速由仿真粒子测量；目标/实际量导线只辅助观察等效静态液位，不从透明画面估算 mL。

![2026-11-21 实时求解得到的蓝色下落水滴](docs/images/ai_visible_flow.png)

原 AI 入口搜索三个停止反馈参数，quick/full 候选均未胜过基准。V2 用手写粗到细控制与三组有限参数标定提高精度，但动作更慢。两者都不是 PPO、神经网络或六关节端到端控制。

### 原场景基准结果

以下为原手写反馈基准在同一初始场景的三次 Isaac Sim 实时物理测试；并非新学习策略成绩或跨场景成功率统计。

| 目标 | 最终入杯 | 误差 | 仿真时长 |
| --- | ---: | ---: | ---: |
| 20 mL | 19.936875 mL | −0.063125 mL | 17.82 s |
| 30 mL | 29.755250 mL | −0.244750 mL | 18.85 s |
| 40 mL | 39.745125 mL | −0.254875 mL | 20.02 s |

三次均自动扶正，未检测到洒水；5330 个粒子及总质量不变，复位位置误差为 0。控制器依据已入杯量、预计落杯的空中余流及流速判断停止时机。摘要见 [results/target_volume.json](results/target_volume.json)。

<details>
<summary>定量倒水的历史训练轮次、失败记录与 40 mL 复验</summary>

[40mL粗倒与回倾复验](docs/UPSTREAM40_20261128.md)完成33次实时执行：旧洒2粒初态修为零洒出，十个新初态均通过±0.5mL、24秒完整回位及最多洒1粒要求。平均完整动作由14.39缩为4.95秒；MAE由0.206变为0.270mL，精度没有提高。20/30mL与GUI默认保持原版。

[40mL首轮组合复验](docs/BALANCED40_20261128.md)、[粗倒减速复验](docs/COARSE40_20261128.md)、[首轮优化](docs/FIRST40_20261128.md)都在十个新初态上做到水量进入 ±0.5 mL，但联合验收仍多次停在 9/10，没有整体胜出或更新默认。

[30/40mL条件式扩展](docs/RETRY3040_20261128.md)：30mL两组均10/10，40mL均9/10。40mL一例收到40.527297mL，仍判失败。没有测试选模，不升级默认。

[20mL条件式第二次补水](docs/RETRY20_20261128.md)：±0.5mL由单次策略8/10提升至10/10。原严格±0.1%仍1/10。

[20mL落稳补水课程](docs/REFINE20_20261128.md)、[固定20mL、±1mL入门课程](docs/EASY20_20261128.md)、[V12真实响应学习](docs/ADAPTIVE_RESPONSE_V12_20261127.md)、[细粒子 V9](docs/FINE_V9_20261127.md) 和 [11月23–24日开发试点](docs/DEVELOPMENT_PILOTS_20261124.md) 的完整口径仍保留在各自报告中。入门课程候选与基准相同，无学习提升；V12 与 V9 未过严格剂量门槛，不更新 GUI 默认。

- [12 秒补水](docs/CORRECTION_12S_20261123.md)：±0.2 mL 为 6/9 对 3/9，未部署新 GUI 默认。
- [剂量窗口续训](docs/DOSE_WINDOW_V7_20261123.md)、[剂量窗口](docs/DOSE_WINDOW_20261123.md)、[固定嘴 V4](docs/PIVOT_V4_20261122.md)、[五秒 V3](docs/FAST_V3_20261122.md)：计量未通过。
- [精密 V2](docs/PRECISION_V2_20261122.md)：9/9 进入 ±0.1 mL，更准但更慢。
- [完整预算轮](docs/AI_TRAINING_FULL_20261122.md)、[快速轮](docs/AI_TRAINING_RESULTS.md)：CEM 搜索未找到精度提升。

</details>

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

这 11 秒来自同一分。脚本模拟玩家的 WASD 操作，橙色球拍先发球，Franka 通过顶视相机追踪黄色冰球，并预测直球和侧壁反弹。亮起的键对应当时的输入，两侧数字是本分各自的触球次数。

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

Franka 从传送带上逐件抓取，用顶视 RGB-D 区分圆件与棱角件，再用筐顶深度相机选落点。默认策略 `rb_turbo_v8c` 在六张 44 件独立配对评测单上达到 **262/264（99.24%）严格通过、28.64 严格件/仿真分钟**；其中 3 单冻结复核 **132/132**，零样本未见 8 形状迁移 **48/48**。

这一张八件订单全部严格通过，圆筐 4 件、方筐 4 件，0 次回程接触。同一固定种子 `87216402` 的整单耗时由 12 月 4 日的 38.38 仿真秒缩至 **21.58 仿真秒**。第六件大切角板以原速展示，腾空 17 帧（84.97 mm）后落稳。

[下载 MP4（720p）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/franka_conveyor_shapes.mp4) · [查看八件的验收记录](results/conveyor_demo_20261209.json) · [进化记录](training_lab/tabletop_sorting/CONVEYOR_SORTING.md#2026-12-09-高抬升回程提前视觉判稳与高速零滞后迭代) · [学习记录](docs/learning_log.md#2026-12-09-连续来料高抬升回程提前视觉判稳与高速零滞后升级286-件仿真分钟复核-132132)

<a id="h1-把碗放进碗槽"></a>

## H1 抓碗与放槽

### P24 近景 · 搬运中给拇指减力

<p align="center">
  <a href="docs/demos/h1_bowl_relief_p24.mp4"><img src="docs/demos/h1_bowl_relief_p24_preview.gif" width="720" alt="H1 从碗沿两侧夹起橙色碗，搬运时调整握力，等绿色槽垫接住碗再张开手指。下栏显示两指接触力。"></a>
</p>

这只碗直径 **74.25 mm**，重 **63.49 g**。点击动画看半速回放。视频约 **7.5 秒**时，控制器请求拇指小幅卸力。约 **12 秒**时，碗槽开始承重，随后两指松开。这段近景用 Blender 按仿真记录的姿态渲染，下栏显示仿真时间和两指法向接触力。该次搬运没有滑落，撤手没有复碰，物理压入峰值为 **0.747 mm**，低于 1 mm 验收线。

首次验收的 **300 个新随机工况**中，P21、P23、P24 分别严格通过 **290、294、298** 次。P24 的 300 次都放稳了，其中 2 次在搬运时拇指压入超限。加上后续七轮同场对照，P24 在 3,100 个不同工况中严格通过 **3,045 次（98.23%）**，尚未稳定达到 99%。[查看 P24、P30、P31 在同一组 1,000 个新工况中的表现](docs/H1_BOWL_EVOLUTION.md#h1-p30-p31)

[下载近景 MP4（约 16 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_bowl_relief_p24.mp4) · [这次抓放的验收摘要](results/h1_bowl_relief_p24_20261230.json) · [P4–P36 策略演进与失败复盘](docs/H1_BOWL_EVOLUTION.md) · [三方对照图](docs/images/h1_bowl_p24_comparison.png)

<a id="h1-p4"></a>

### P4 近景 · 从斜垫夹起碗，等槽垫承重再松手

<p align="center">
  <a href="docs/demos/h1_bowl_pose_p4.mp4"><img src="docs/demos/h1_bowl_pose_p4_preview.gif" width="640" alt="H1 右手从碗沿下方夹起橙色碗，越过隔板，放进绿色碗槽后撤手。下方同步显示拇指和食指的法向力。"></a>
</p>

同一只 **直径 74.5 mm、倾斜 4.7°** 的碗，原策略没能抬起。P4 根据碗径、倾角和位置调整入手姿态。画面下方显示两指的法向力。视频约 **第 12 秒**，绿色槽垫开始承重，随后两指卸力。碗留在槽内，搬运中没有滑落。

四个镜头来自同一次仿真，按半速回放。近景未见明显穿模。手与碗的最大物理压入为 **0.347 mm**，可见网格最大重叠估计为 **0.394 mm**，均低于 1 mm 验收线。撤手时拇指轻擦碗沿，碗保持稳定。

这次演示选自大碗倾斜组。三组独立工况合计，严格通过数从 **164/180** 提高到 **167/180（92.78%）**，其中新工况确认组从 57/60 降至 54/60。

[下载近景 MP4（约 16 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_bowl_pose_p4.mp4) · [动作时间与分组对照](docs/learning_log.md#h1-p4-dec26) · [验收摘要](results/h1_bowl_pose_p4_20261226.json)

### 固定碗径 · 随机起点抓放

| 夹住碗壁，离开桌面 | 从抓取到松手 · 点击动画观看 MP4 |
| :---: | :---: |
| <img src="docs/images/h1_bowl_slot_view.jpg" width="310" alt="H1 的右手从外侧夹住橙色碗，碗底离开桌面"> | <a href="docs/demos/h1_bowl_slot.mp4"><img src="docs/demos/h1_bowl_slot_preview.gif" width="540" alt="H1 夹起碗，越过隔板，等绿色槽垫承重后松手撤回"></a> |

H1 用右手从两侧夹起碗，碗底最高离桌约 **113 mm**。绿色槽垫接住碗后，手指张开，碗底停在离桌 **32 mm** 的位置。视频来自第二批的 9 号工位，四个镜头展示同一次动作，0.8 倍速播放。碗在仿真开始后只靠接触运动。

**两批新碗位共 119/120 次通过（99.17%）**。120 次都完成承重抬升、搬运、落槽和松手。额外检查可见网格时，有一次撤手的重叠估计超过 1 mm，保守计为未通过。视频所在的第二批为 **60/60**。测试使用同一款碗，起点在两个水平方向各随机偏移 ±12 mm，H1 双腿固定。

[下载 MP4（约 10 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_bowl_slot.mp4) · [训练方法与配对结果](docs/learning_log.md#h1-exterior-grip-dec15) · [验收摘要](results/h1_exterior_grip_20261215.json) · [旧版穿模复核](docs/learning_log.md#h1-bowl-slot-dec15)

<a id="h1-多排并行抓碗"></a>

### 多台并行抓碗（24 机多排 PPO 展示）

| 24 台并行入槽终帧 | 4 排 × 6 列同步抓碗入槽 · 点击动画观看 1080p MP4 |
| :---: | :---: |
| <img src="docs/images/h1_bowl_multirow_view.jpg" width="310" alt="4 排 6 列共 24 台 Unitree H1 完成纯物理抓碗并直立放进绿色碗槽"> | <a href="docs/demos/h1_bowl_multirow.mp4"><img src="docs/demos/h1_bowl_multirow_preview.gif" width="540" alt="24 台并行 Unitree H1 同步俯抓白碗、越过隔板并直立放入绿色碗槽"></a> |

这是 512–1024 环境多排 PPO 的代表性同场实录：**4 排 × 6 列共 24 台 H1** 在 `±12 mm` 随机碗位下同步抓取放槽。片中 **24/24 举升并运抵槽口、22/24（91.7%）严格直立入槽**。同策略在冻结 60 个随机碗位达 **60/60**，512 碗未见评测续训后为 **480/512（93.8%）**。MuJoCo-Warp 默认接触刚度下，指尖捏合约有 `2.79 mm` 弹性压缩；固定设施穿模为 `0.00 mm`。

[下载 MP4（1080p，8 秒）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_bowl_multirow.mp4) · [多排 PPO 审计汇总](results/h1_bowl_slot_20261214.json) · [迭代记录](docs/learning_log.md#h1-bowl-slot-dec14)

<a id="h1-千台级并行抓碗"></a>

### 千台级并行抓碗（900 台 30×30 · 由远到近）

| 千台级训练阵列 | 30×30 方阵 · 远景切入近景看动作 |
| :---: | :---: |
| <img src="docs/images/h1_bowl_dense_view.jpg" width="310" alt="900 台 Unitree H1 排成 30×30 方阵同时抓碗"> | <a href="docs/demos/h1_bowl_dense.mp4"><img src="docs/demos/h1_bowl_dense_preview.gif" width="540" alt="900 台 H1 由远到近：方阵全景后切入近景抓碗动作"></a> |

训练侧用 SuperMimic 在 **1536** 个并行环境上续训。首页这段用已保存的最优权重渲 **900 台（30×30 方阵）**：先远景看规模，再淡入近景看清抓碗。近景交错 SuperMimic 与两套 Peak PPO 权重，各台相位不同。

[下载 MP4（1080p）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_bowl_dense.mp4) · [验收摘要](results/h1_bowl_dense_20261218.json) · [学习记录](docs/learning_log.md#h1-bowl-dense-dec18)

<a id="h1-双手托箱"></a>

### 新例子：双手托箱

| 托起纸箱 | 多台并行 · 点击动画观看 MP4 |
| :---: | :---: |
| <img src="docs/images/h1_box_carry_view.jpg" width="310" alt="多台 Unitree H1 双手从下方托住纸箱"> | <a href="docs/demos/h1_box_carry.mp4"><img src="docs/demos/h1_box_carry_preview.gif" width="540" alt="六台 H1 双手托起纸箱，箱子离开窄支撑"></a> |

Unitree H1 用双手从下方托住自由刚体纸箱。箱子先压在中间窄支撑上，双手伸入箱底后上托；支撑降下后，箱子只压在手上。箱子约 0.03 kg，位姿不写死，靠接触承重。腿保持站立。

60 台并行录制时 **59/60（98.3%）** 完成托住。最优检查点为 `model_300`。首页影片用该检查点做 6 台同场回放，约 4 秒，片段末尾 6/6 托住。[验收摘要](results/h1_box_carry_20261211.json) · [学习记录](docs/learning_log.md#h1-box-carry-dec11)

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

### 探索：H1 纯 3D 点云多物体通用世界模型（PointNet FiLM-V10 五区段 MoE + `WorldModelV2` 在线 `mppi_v2` · 12,288 机配对大考 · 全 9 类宏均值突破 `51.70%` · 零样本 `UNSEEN4` 6.59× 跃升至 `37.99%`）

| 6 类物体在手实接触搬运（含 3 类零样本未见几何） | 全程持握触桌轻放 + 16 机零样本 `mug_tall 15/16` 与 `cup 16/16` · 点击观看 1080p MP4 |
| :---: | :---: |
| <img src="docs/images/h1_world_model_view.jpg" width="310" alt="同一套纯 3D 点云 PointNet FiLM-V10 五区段 MoE + WorldModelV2 策略实接触搬运杯子、方盒、白碗以及零样本未见瓶子、宽罐与高马克杯"> | <a href="docs/demos/h1_world_model.mp4"><img src="docs/demos/h1_world_model_preview.gif" width="540" alt="H1 使用纯 3D 点云 PointNet FiLM-V10 + WorldModelV2 mppi_v2 世界模型全程持握至触桌轻放 6 类物体（含 3 类零样本未见几何）及 16 机零样本 mug_tall 与 cup 并行阵列"></a> |

这套策略运行时严格不输入任何物体尺寸、质量、摩擦或类别标签，仅凭带噪 48 点可见表面 3D 点云与真实本体/全手触觉闭环决策；全部 6 类官方未见几何（`bottle / plate / mug_tall / can_wide / brick_rect / saucer`）保持 100% 严格隔离于训练与选型之外，且默认 2 子步与原碰撞几何不变。针对 Stage-13 `FiLM-V9` 存在“多几何共享专家引起 `bowl / bottle` 梯度串扰回吐 `-3.73 pp`、宽长柱（`mug_tall` 类）在 Phase-6 早触桌后因 `early_rel` 锁死与半弯食指勾边频发翻倒、世界模型落桌窗口误差仍偏高”三项瓶颈，本轮（Stage-14）推出完全 opt-in 的 **`--arch film_v10`** 与 **`--release_mode wide_clear_v15`**：① 严格基于纯点云双轴均宽 `0.5*(wx+wy)`、高度与锥度构建**五区段平滑可微凸门控 MoE**（`g_shallow` / 锥形碗 `g_mid_taper` / 直壁中体 `g_mid_straight` / 冻结 `SOUP_V8` 窄高柱 `g_tall_narrow` / 宽长柱 `g_tall_wide`），彻底消除 `bowl` 与直壁固体、`cup/bottle` 与宽长柱之间的梯度串扰，并将 `GraspPoseNet` 升级至 6-D（新增抬升高度修正 `d_lift` 与核心参考锚点防过夹）；② 在 `wide_clear_v15` 中为宽长柱解锁 Phase-6 `early_rel` 与全开余弦张指 `s_ix_box`，同时保留窄高柱（`cup / bottle`）与 `wide_clear_v13` 逐位一致，并为薄盘开放独立夹紧上限 `1.42`；③ 强化 `WorldModelV2` 落桌窗口过采样（`wm_place_frac=0.55`），将训练 8 步开环误差进一步压低至 **`4.9 mm`**（`bowl 11.99 -> 9.29 mm`、`mug_tall 11.61 -> 8.50 mm`、`cup 3.32 -> 2.38 mm`、`saucer 40.14 -> 26.73 mm`）。在**与 `FiLM-V9` / `SOUP_V8` 100% 逐位同 `order_sha256` 的 12,288 机配对确定性大考**中：全 9 类 6,144 机严格通过数由 `3,389 (55.16%)` 跃升至 **`3,598/6,144 (58.56%，+209 vs FiLM-V9 / +280 vs SOUP_V8)`**，**全 9 类宏均值历史上首次突破 50% 达 `51.70%`（`+4.48 pp vs V9` / `+13.78 pp vs V8`）**；零样本 **`UNSEEN4`（1,024 机）飙升至 `37.99%`（`389/1,024`，`6.59× SOUP_V8`）**，其中零样本 `mug_tall` 暴涨 **`+24.61 pp`** 至 **`69.14%`（纯策略 `71.48%`，`88.6× V8`）**、`saucer` 创历史新高 **`7.81%`**（`inv=0`）；传统 5 物体大举收复 `+2.76 pp` 至 **`62.68%`（`3,209/5,120`，且全新独立种子 `62.81%` 高于常规种子 `62.54%`）**，其中 **`bowl` 创全历史新高 `58.11%`（`+11.14 pp vs V9`，反超 `SOUP_V8 56.74%`）**、零样本 `plate` 达 **`2.93%`** 反超 `SOUP_V8`；全 6,144 机无效环境降至 **`1/6,144 (0.016%)`**（8/9 类物体全 `0` 无效），且同权重 `WorldModelV2 + mppi_v2` 在传统 5 物体（`+2`）与 `UNSEEN4`（`+5`）双向净胜纯策略（合计 `+7`，9 类宏均值 `+0.24 pp`）。

| 物体 | 划分 | 同权重纯策略 (`FiLM-V10`) | **同权重 `WorldModelV2 + mppi_v2`（净增 / 介入率）** | `FiLM-V9` 对照 | `SOUP_V8` 对照 | 落稳 XY 误差 / 倾角 | `WMv2` 8 步开环均值误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cup`** | 训练集 (1,024) | 95.80% (981) | **96.39% (987)** *(**+0.59 pp / +6**, ov 0.7%)* | 95.70% | 96.68% | `8.3–8.6 mm / 1.13–1.15°` | **2.38 mm / 1.98°** |
| **`box`** | 训练集 (1,024) | 79.20% (811) | **78.91% (808)** *(-0.29 pp, ov 1.5%)* | 81.15% | 83.89% | `19.8–20.0 mm / 0.08–0.09°` | **4.76 mm / 3.69°** |
| **`bowl`** | 训练集 (1,024) | 57.52% (589) | **58.11% (595)** *(**+0.59 pp / +6, +11.14 pp vs V9**, ov 5.3%)* | 46.97% | 56.74% | `23.7–24.3 mm / 0.00°` | **9.29 mm / 6.81°** |
| **`bottle`** | **零样本未见** (1,024) | **78.42% (803)** | **77.05% (789)** *(**+2.83 pp vs V9**, ov 0.5%)* | 74.22% | 78.52% | `13.3–13.4 mm / 1.84–1.98°` | **10.84 mm / 6.30°** |
| **`plate`** | **零样本未见** (1,024) | 2.25% (23) | **2.93% (30)** *(**+0.68 pp / +7**, 反超 V8, ov 0.7%)* | 1.56% | 2.44% | `32.0–32.4 mm / 1.30–1.78°` | **23.56 mm / 20.00°** |
| **`can_wide`** | **零样本 `UNSEEN4`** (256) | 69.92% (179) | **73.44% (188)** *(**+3.52 pp / +9, 5.53×** V8, ov 0.9%)* | 73.44% | 13.28% | `23.9 mm / 1.26°` | **7.06 mm / 5.22°** |
| **`mug_tall`** | **零样本 `UNSEEN4`** (256) | **71.48% (183)** | **69.14% (177)** *(**+24.61 pp vs V9, 88.6×** V8, ov 1.0%)* | 44.53% | 0.78% | `17.1 mm / 1.33°` | **8.50 mm / 5.58°** |
| **`saucer`** | **零样本 `UNSEEN4`** (256) | 6.25% (16) | **7.81% (20)** *(**+1.56 pp / +4, 1.54×** V8/V9, ov 0.8%)* | 5.08% | 5.08% | `34.7 mm / 2.12°` | **26.73 mm / 18.79°** |
| **`brick_rect`** | **零样本 `UNSEEN4`** (256) | 2.34% (6) | **1.56% (4)** *(-0.78 pp, ov 0.8%)* | 2.34% | 3.91% | `29.4 mm / 0.04°` | **5.80 mm / 8.22°** |

> **12,288 机配对汇总**：传统 5 物体（5,120 机）`FiLM-V9 59.92% (3,068)` → `FiLM-V10` 纯策略 `62.64% (3,207)` → **`mppi_v2` `62.68% (3,209, +141 vs V9 / +2 vs 纯策略)`**（4 物体 `77.61%`、3 训练 `77.80%`，新鲜种子 `62.81% > 常规种子 62.54%`）；零样本 **`UNSEEN4`（1,024 机）**`SOUP_V8 5.76% (59)` → `FiLM-V9 31.35% (321)` → `FiLM-V10` 纯策略 `37.50% (384)` → **`mppi_v2` `37.99% (389, +68 vs V9 / +5 vs 纯策略, 6.59× V8)`**；全 9 类 6,144 机合计 `SOUP_V8 54.00% (3,318)` → `FiLM-V9 55.16% (3,389)` → `FiLM-V10` 纯策略 `58.45% (3,591)` → **`mppi_v2` `58.56% (3,598, +209 vs V9 / +280 vs V8 / +7 vs 纯策略)`**，全 9 类宏均值 **`51.70% (+4.48 pp vs V9 / +13.78 pp vs V8)`**，`invalid = 1/6,144 (0.016%)`。

首页视频已按逐帧局部放大接触复核（`f085/f115/f135/f155/f175/f230`）更新为 `FiLM-V10 + WorldModelV2 + mppi_v2` 全程实接触搬运 8 段 1080p 实录，涵盖 6 类单机特写（`cup 1.3 mm / 0.20°`、`box 11.7 mm / 0.08°`、`bowl 6.1 mm / 0.00°` `mppi_ov 14.8%`、零样本 `bottle 8.4 mm / 0.61°`、零样本 `UNSEEN4 can_wide 30.2 mm / 1.60°`、零样本 `UNSEEN4 mug_tall 9.8 mm / 0.69°`）及两套 16 机并行阵列：**16 机零样本 `UNSEEN4 mug_tall` 达成 `15/16` 零脱手搬运触桌、`13/16` 严格直立落稳**，以及**16 机 `cup` 达成 `16/16 (100%)` 零脱手搬运触桌、`16/16 (100%)` 全员严格直立落稳**。

[下载 MP4（1080p）](https://github.com/LHappyCureall/isaac-sim-fluid-lab/raw/refs/heads/main/docs/demos/h1_world_model.mp4) · [12,288 机配对评测摘要（FiLM-V10 + WMv2）](results/h1_world_model_20261231_s14_film_v10.json) · [Stage-14 五区段 MoE 记录](docs/learning_log.md#h1-world-model-s14-film-v10-dec31) · [FiLM-V9 归档](results/h1_world_model_20261231_p0p1_film_v9.json) · [FiLM-V8 归档](results/h1_world_model_20261230_film_v8.json)
