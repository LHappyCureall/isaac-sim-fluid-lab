# Franka 三杯搬运

双击`training_lab/cup_handling/play_franka_cup_orders.bat`。顶视相机读取三个取杯位的颜色，Franka 按订单顺序把每只空杯直接搬到同色托盘格。每杯抓取一次，到位后松爪并退开。

![仿真顶视相机看到的三只空杯](camera.png)

A 为红杯、B 为绿杯、C 为蓝杯。默认取杯位从左到右为 B、C、A，搬运顺序为 A、B、C。可以在 PowerShell 传入不同排列，两个参数都需要把 A、B、C 各写一次。

```powershell
.\training_lab\cup_handling\play_franka_cup_orders.bat --layout CAB --sequence BCA --seed 12652
```

使用单独的 Git 工作副本时，将 `ISAAC_SIM_ROOT` 指向带有 `python.bat` 的 SDK 目录。需要同工作区的 Panda IK、Franka 资产、SDK 马克杯和单杯实验标定的每指 30 mm 夹持参数。[单杯项目的资源说明](../franka_cup_cell/README.md)

## Isaac Sim 搬运复测

| 初态 | 取杯区从左到右 | 搬运顺序 | 最大落点误差 | 整单 |
| --- | --- | --- | ---: | --- |
| 12121 | BCA | ABC | 1.88 mm | 通过 |
| 12652 | CAB | BCA | 2.06 mm | 通过 |
| 12653 | ABC | CAB | 0.48 mm | 通过 |

每单耗时 24.35 仿真秒。复测使用 PhysX 刚体接触和 RTX 顶视 RGB。杯位有最多 2.5 mm 平面扰动，杯重在 49–59 g，初始转角在 ±6° 内。

验收逐杯检查搬运中至少抬离台面 50 mm、双指接触采样比例至少 80%，松爪后连续 0.6 秒落稳，以及整单结束时仍在正确色格。落位容差为 8 mm，稳定倾角上限为 5°。每次运行会在 SDK 的 `droplet_out/franka_cup_transport/demo_*` 下保存相机图像、接触采样与最终结果。
