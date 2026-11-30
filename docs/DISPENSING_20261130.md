# 一管水连续分装

2026-11-30 在 Isaac Sim 的 Newton/Warp 求解器中测试了两种任务。固定双杯要求先倒 20 mL 再倒 25 mL。流水线则让每只杯都接 10 mL，容差均为 ±0.5 mL。两种任务都按杯内粒子计算实收量。

| 任务 | 测试范围 | 实收结果 | 峰值洒出 |
| --- | --- | --- | --- |
| 固定双杯 | 18 次仿真，其中 3 个新初态做基准与候选配对 | 候选 A 杯平均绝对误差 2.095 mL，B 杯 4.091 mL，两杯同时达标 0/3 | 候选 0 粒 |
| 间歇送料 | 3 个新初态，每次连续灌装 4 杯 | 12/12 杯合格，9.684–10.117 mL | 0 粒 |
| 匀速送料 | 3 个新初态，每次连续灌装 4 杯 | 12/12 杯合格，9.822–10.097 mL，最大绝对误差 0.178 mL | 0 粒 |

匀速线杯距 18 cm，带速 1.875 cm/s，每 9.6 秒到一杯。控制器根据本次开始时管内的余水量调整倾角。先在间歇线完成标定，再用匀速线的三个训练初态调整，用验证初态选定参数后才开始独立测试。第一批两杯用时 19.2 仿真秒，第二批含末杯出站用时 21.0 秒。每轮四杯共享一管水，独立样本是三轮。[双杯配对数据](../results/dispensing_20261130/dual_cup.json) · [间歇送料](../results/dispensing_20261130/indexed.json) · [匀速送料](../results/dispensing_20261130/continuous.json) · [冻结参数](../results/dispensing_20261130/continuous_policy.json)

![双杯分装各训练轮误差和三个独立初态的实收量](images/dual_cup_20261130.png)

### 补水后还能倒准吗？

| 工程测试 | 三次运行的实收范围 | 合格杯数 | 补水期间 |
| --- | --- | --- | --- |
| 每轮灌 8 杯，中间补水一次 | 9.763–10.137 mL | 24/24 | 每轮 3 只过站杯保持空杯 |
| 每轮灌 12 杯，中间补水两次 | 9.743–10.176 mL | 36/36 | 每轮 6 只过站杯保持空杯 |

补水工位从预置库存中逐粒释放水，在管口指定位置赋予初速度，随后继续求解液体。八杯测试实际只补入约 28.737 mL，控制器仍能用余水完成后四杯。十二杯测试前三个初态连续合格，沿用了四杯策略的参数。这个试验允许失败后调参并重启连续合格计数，因此单列为工程记录。两组均记录到零洒出。结论限于这几个仿真初态和指定的供水方式。八杯入口的现有源码摘要与运行时摘要不同，十二杯原协议只记录了入口路径；两个源码文件作为开发参考，水量取自当日保存的运行记录。[八杯实测](../results/dispensing_20261130/refill.json) · [十二杯实测](../results/dispensing_20261130/feed.json)

### 运行条件

使用单独安装的 Isaac Sim SDK Python，从仓库根目录运行。几何模块会核对本地生成的 Franka 关节轨迹缓存；需准备与模块哈希一致的输入。重建缓存的字节若有差异，应另建并验证新的实验版本。机器人资源按仓库说明自行准备。[几何准备工具](../tools/training/prepare_mouth_pivot_lift_path.py) · [几何和依赖说明](PIVOT_V4_20261122.md)

```powershell
& "$env:ISAAC_SIM_ROOT/kit/python/python.exe" -B projects/pour_policy_conveyor/train_line.py --output droplet_out/pour_policy_conveyor/line_001
& "$env:ISAAC_SIM_ROOT/kit/python/python.exe" -B projects/pour_policy_conveyor/train_conveyor.py --indexed-training droplet_out/pour_policy_conveyor/line_001 --output droplet_out/pour_policy_conveyor/continuous_001
& "$env:ISAAC_SIM_ROOT/kit/python/python.exe" -B projects/pour_policy_conveyor/review_line.py droplet_out/pour_policy_conveyor/continuous_001
```

训练使用新的输出目录。需要回看时，运行 [场景导出器](../projects/pour_policy_conveyor/make_line_scene.py) 并传入已完成的实验目录，用 Isaac Sim 打开生成的场景，选择 `/World/LineCamera` 并播放。两种补水入口读取 `continuous_001/frozen_policy.json`，分别写入 `refill_001` 和 `feed_001`。[固定双杯训练](../projects/pour_policy_dual_cup/train_split.py) · [单次补水](../projects/pour_policy_conveyor/refill_line.py) · [两次补水](../projects/pour_policy_conveyor/continuous_feed.py)

### 单杯 40 mL 界面验收

11 月 29 日另完成三次有画面的运行，其中两次使用同一初态比较暂停与连续播放。两次均收到 39.760 mL，另一初态收到 39.701 mL。三次都在 4.95 仿真秒回位，随后观察 2 秒，峰值洒出为零。归档的是这次验收对应的两份源码，原工作区还需提供脚本校验的协议、权重和缓存。`ISAAC_FLUID_PROJECT_ROOT` 指向准备好这些依赖并按原相对目录放置源码的项目根目录。[GUI 验收数据](../results/dispensing_20261130/gui40.json) · [对应源码快照](../research/gui40_20261129/robot_target_volume_40ml.py)
