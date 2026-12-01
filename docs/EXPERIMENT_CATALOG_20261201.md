# 实验索引与本地归档

2026-12-01 对照本地实验入口、结果目录与仓库记录。下表使用原运行结果。归档时重新核对了 Franka 精细操作的 14 份轨迹、流水线的逐轮记录、曲棍球的测试计数与策略文件。此次没有重新运行物理仿真。

| 主题 | 本次补录的证据 | 源码与结果 |
| --- | --- | --- |
| Franka 精细接触 | 样品盒初始偏转 −6°、0°、+6° 均成功入槽，静置中心误差 0.182–0.269 mm。弹性探头 3/3 通过恒力扫描，2 个刚性对照都失败。触觉寻边原配置 0/3，单点标定后在 3 个新条件下全部通过，误差 0.046–0.086 mm。 | [实验入口](../projects/franka_precision_pilots/franka_precision_pilots.py) · [14 组数据](../results/case_catalog_20261201/precision.json) |
| 传送带分装 | 驻站补水每批 8 杯、每杯 10 ± 0.5 mL。6 批中 4 批通过，最后 3 批连续通过，39/48 杯在容差内，峰值洒出均为 0 粒。单管交替向宽窄杯倒 14、6、12、8 mL 的最后一版有 16/24 杯达标，整批通过 0/6。此前三版共有 5 轮完整失败记录，另有 3 份未写入回合汇总的轨迹。开发中重复使用的种子计作开发尝试。 | [驻站补水](../projects/pour_policy_conveyor_variants/station_hold.py) · [变剂量分装](../projects/pour_policy_conveyor_variants/variable_dose.py) · [逐杯结果](../results/case_catalog_20261201/conveyor.json) |
| 空气曲棍球 | 左、中、右三种来球均成功回击，球拍停驻对照未回击。早期相机策略测试回击 2/8，中间一版因标定点误差最高 140.4 mm 停在击球测试之前，随后一版视觉和仿真状态对照各回击 8/8。这个分母是预设来球数。 | [物理可行性入口](../projects/franka_air_hockey/air_hockey.py) · [视觉与操作测试](../results/case_catalog_20261201/hockey.json) · [交互比赛和 136 分战术测试](FRANKA_AIR_HOCKEY.md) |
| 海底铺缆 | 随机礁几何路线 30/30 通过。缆的物理验收 0/2 通过；固定关节夹持测试通过；行走铺缆失败。 | [独立研究报告](REEF_RESEARCH_20261201.md) · [逐例数据](../results/case_catalog_20261201/reef_research.json) |
| 液滴、水冠与外观 | 16 个早期工况各取最后一次采样，保留时间、粒子高度范围、最大径向扩展。各工况采样时刻不同，数据用于回查。另归档材质工具、时间线播放、机器人预览和五种桌面渲染对照。 | [早期脚本](../projects/droplet_impact_pilots/) · [采样表](../results/case_catalog_20261201/impact.json) · [桌面图](images/milkcrown_table_options.png) |
| 目标水量倒水 | 补录精密 V2、快速 V3 和直达路径 V4 共 16 组正式训练前的工程试点，以及静止、求解器加速和响应采集预检。无效物理回合的剂量仅表示终止时记录值。 | [试点摘要](../results/case_catalog_20261201/pouring_pilots.json) · [40 mL 手动 GUI](../robot_target_volume_40ml.py) · [已验收的 40 mL 策略](UPSTREAM40_20261128.md) |

![三个 Franka 接触试验的轨迹与误差](images/franka_precision_pilots_20261201.png)

**运行精细操作示例**　在仓库根目录的 PowerShell 中运行下列命令。`ISAAC_SIM_ROOT` 指向安装目录，输出目录须为新目录。样品从已知位姿开始；接触力由 PhysX 求解器给出。实验采用逆运动学、反馈控制及单点偏置标定，结果覆盖所测初态与材料。

~~~powershell
& "$env:ISAAC_SIM_ROOT/python.bat" projects/franka_precision_pilots/franka_precision_pilots.py --task rack --case 1 --record-scene --out droplet_out/rack_demo_01
~~~

**回看已有训练**　定量倒水的 [精密 V2](PRECISION_V2_20261122.md)、[5 秒快速 V3](FAST_V3_20261122.md)、[固定嘴 V4](PIVOT_V4_20261122.md)、[细粒子 V9](FINE_V9_20261127.md)、[任意目标响应实验](ADAPTIVE_RESPONSE_V12_20261127.md) 和 [两杯与等量流水线](DISPENSING_20261130.md) 均有独立报告。完整轮次、开发试点、演示录像各自保留原日期和验收口径。

**复现条件**　40 mL 手动入口使用 `ISAAC_FLUID_PROJECT_ROOT` 指定的项目和原策略核验所需的本地输入。当前演示默认回位后额外观察 0 帧；11 月 29 日验收使用了 120 帧。变剂量传送带使用独立的运动和液体模块，需要另行准备机器人几何缓存。逐步原始日志、用户对局、SDK 和第三方资产保存在本地。
