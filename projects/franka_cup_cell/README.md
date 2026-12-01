# Franka 马克杯灌装摆盘

![Franka 用两指夹起空杯，右侧为灌装料斗，后方为绿色托盘](../../docs/images/franka_cup_cell_pick.png)

Franka 从左侧夹起空杯，在灌装位放下并松爪。夹爪退开后，装有一份水的料斗移到杯口上方，打开滑板，让水在重力作用下落入杯中。料斗退回后，Franka 根据杯子的实际位姿再次抓取，把装水的杯子运到托盘，松爪并退开。

在 Windows 上双击`training_lab/cup_handling/play_franka_cup_cell.bat`。演示会在单独的 Isaac Sim 窗口自动运行一次。每次在 SDK 根目录下的 `droplet_out/franka_cup_cell/demo_*` 保存新的结果和取样记录。要更换初态，可以从 PowerShell 运行 `.\training_lab\cup_handling\play_franka_cup_cell.bat --seed 42`。使用单独的公开仓库时，将 `ISAAC_SIM_ROOT` 指向本机 Isaac Sim 安装目录。

## 工位与资产

- 实测环境为 Windows 上的 Isaac Sim 6.2.0。使用 SDK 自带的 `exts/isaacsim.pip.newton/pip_prebundle/mujoco_warp/test_data/mug/mug.obj` 和同目录 `mug.xml` 的碰撞几何。杯子整体等比例缩至 72%，杯身外径约 64 mm，含把手的宽度约 89 mm。手指从杯身两侧夹持，杯把朝侧面。
- 使用之前倒水项目的 Panda USD 和 SDK 附带的 Panda URDF。模型默认放在 SDK 的 `assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda`，也可用 `CUP_CELL_FRANKA_USD` 指向本地对应模型。夹爪最大开度为 80 mm。
- 杯子是自由刚体。关节驱动和指间摩擦承担搬运。料斗和闸门按给定轨迹运动，375 个 PhysX PBD 流体粒子从开始到结束持续求解。按水的密度将总质量 10 g 折算为 10 mL，每粒约 0.0267 mL。根据粒子在**实际杯体坐标系**内的位置计算留存量。

## 标定和验收

2026-12-01 的 4 轮标定中，每指 26 mm 与 30 mm 两档均成功 2/2 次，搬运时的每指平均法向力分别为 7.87 N 和 2.78 N。选定 30 mm 后，3 组独立初态均完成全流程，每次 18.3 仿真秒；最终杯中均有 375 粒（10.00 mL），摆盘误差分别为 0.165、0.121 和 0.184 mm。关节轨迹由逆运动学控制，本次只标定夹紧量；换杯型、视觉找杯和实机抓取尚待验证。

本轮标定一个动作参数，即夹持时**每根手指的位置目标**。两档指令各使用同样两个初态。先按整条任务成功次数排名，再按两段搬运中每指平均法向力选取用力较小的一档。用三个新种子检验冻结参数。初态覆盖杯位每轴 ±4 mm、杯把角度 ±7°、空杯质量 49–59 g。控制器使用仿真杯位和关节状态。

每轮以 120 Hz 推进物理，每 0.05 仿真秒及阶段末读取接触与水量。空杯和满杯都要离台至少 50 mm，搬运阶段至少 80% 的采样要测到两指接触。灌装前检查空杯已松开并停稳，水仍在料斗内。摆盘要求落点距托盘中心不超过 8 mm，松爪后观察 0.6 秒，倾斜不超过 5°。最终至少留住 374/375 粒，落到台面附近的杯外粒子采样峰值至多 1 粒。[独立测试摘要](../../results/franka_cup_cell_20261201.json)

复现标定时使用 SDK 的 Python 运行 `calibrate.py --sdk <SDK目录> --out <新目录>`。`review_cell.py <已完成目录> --out <新摘要.json>` 会从原始轨迹重新检查各阶段。每个独立回合都从新的物理场景启动。
