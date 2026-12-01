# 和 Franka 打空气曲棍球

你用橙色球拍，Franka 用蓝色球拍。机器人通过桌面上方的 RGB 相机看球，预测直球和侧壁反弹，在可达范围内挥拍。摄像机按仿真时间 30 Hz 采样，机械臂以 60 Hz 控制，PhysX 以 240 Hz 计算接触。视觉拦截的起点参考了 [HockeyBot 的视觉和轨迹设计](https://github.com/ME495-EmbeddedSystems/hw3group-HockeyBot)；这里使用本项目的相机、控制器和仿真球桌。

![玩家视角下的橙色球拍、黄色球和 Franka](images/franka_air_hockey_player.png)

## 启动与控制

本例在 Windows 和 Isaac Sim 6.2.0 上验收。克隆本仓库，在仓库根目录打开 PowerShell。将下面的安装位置改成你的 Isaac Sim SDK 路径。准备脚本复用仓库的导入器，从 SDK 自带的 Panda URDF 生成本地 USD。也可以让 `HOCKEY_FRANKA_USD` 指向已经按同一模型转换的 USD。模型和 SDK 由使用者准备。

```powershell
$env:ISAAC_SIM_ROOT = 'D:\isaac-sim'
& "$env:ISAAC_SIM_ROOT\python.bat" -B projects/franka_air_hockey/prepare_hockey_robot.py
.\play_franka_air_hockey_vision.bat
```

开局按 **Enter** 自己发球，或按 **F** 让 Franka 先发。之后每一分由丢分方发球。你进球，黄球回到蓝色球拍前，Franka 自动挥拍。Franka 进球，黄球回到橙色球拍前，按 **W** 上前击球。进球后游戏自动进入下一分。

球出界按死球处理，维持比分，由这一分的原发球方重发。**A/D** 左右移动，**W/S** 前后移动，也可点击方向按钮。**P** 暂停或继续，**R** 重新摆球并保留发球权，**N** 开新比赛。窗口显示 `Local learning ON` 时会在本机记录每分的发球方和结果。死球记为 `dead`，胜率只使用有胜负的记录。`--no-record` 可体验固定策略。

## 它怎样从你打的球学习

每一分只选一套打法。机器人根据第一次挥拍时的来球位置，或发球时相机看到的橙色球拍位置，在直打、瞄左、瞄右以及普通、快挥两档之间选择。两档指令都走 107 mm，前挥用时分别是 0.29 和 0.22 秒。关节驱动、球拍碰撞和来球共同决定实际出球速度。

- 完成并分出胜负的一分给选过的打法记一次赢或输。中途退出、重开、死球和还没选招的球保留记录，均不更新胜率。某个局面每累计三个、七个、十一个……已计分样本后，下一分尝试采样较少的打法。其他时候用平滑胜率选招，替代打法至少有三份真人计分样本才参与常规选择。
- 默认目录为仓库（本机实验为工作区）下的 `droplet_out/franka_air_hockey/human_sessions/<会话>/`。`events.jsonl` 保存局内移动、视觉观测、挥拍、接触和出球，`points.jsonl` 保存每分结果。胜负按整分归因，多拍回合无法由此断言某一次接触决定胜负。重启会读回已有的计分记录。
- 记录里的 `peak_normal_n` 是 PhysX 接触法向力幅值的峰值，`normal_impulse_ns` 是该幅值在一次接触期间的时间积分。出球速度和角度取自接触开始后两个物理步的球速。它们是模拟测量。原始真人数据保存在本机。

在仓库根目录可查看自己的得分统计：

```powershell
& "$env:ISAAC_SIM_ROOT\python.bat" projects/franka_air_hockey/hockey_learning.py droplet_out/franka_air_hockey/human_sessions
```

## 2026-12-01 的测试

共 136 个与脚本守门员的物理回合。每球最多 3 个仿真秒；到时未进球单列。混合研究执行 48 次选参、16 次验证、24 次独立对照。发球研究根据前一轮提出空侧打法，使用新初态执行 24 次验证、24 次独立对照，在独立测试之前冻结选择。

| 独立测试，每种打法 12 球 | Franka 得分 | 对手得分 | 到时未决 |
| --- | ---: | ---: | ---: |
| 混合来球，原策略 | 5 | 0 | 7 |
| 混合来球，候选 | 5 | 1 | 6 |
| 指定 Franka 发球，直发 | 8 | 0 | 4 |
| 指定 Franka 发球，向守门员空侧普通挥拍 | 8 | 0 | 4 |

混合轮最终候选在四个局面选的参数均与原策略相同。两次运行的差异说明渲染与追踪重复时存在波动。专门发球轮在验证中直发进 6/8，普通空侧进 5/8，快速空侧进 4/8；独立测试没有显示空侧得分优势。初始默认继续直打、普通速度，允许用本人的比赛更新偏好。GUI 另测了 F 的物理发球接触、真人记录格式、暂停重开和未选招的失分。以上计数均来自仿真对手。此前截图中的比分没有被当作逐球训练数据。[两轮完整汇总](../results/hockey_tactics_20261201.json)

如需独立复跑，可用 SDK 的 Python 启动 `projects/franka_air_hockey/train_hockey_tactics.py` 和 `train_hockey_serve.py`，各传一个新的 `--out` 目录。它们只向该目录写实验成果，手动启动的比赛使用项目随附的已验收配置。
