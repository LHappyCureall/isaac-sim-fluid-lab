# Franka 训练与演示入口

在 Windows 上双击相应的 BAT。独立克隆此仓库时，先将 `ISAAC_SIM_ROOT` 指向含 `python.bat` 的 Isaac Sim 安装目录并准备各实验所需资产。

[按实验找 Python 源码和场景说明](../docs/EXPERIMENT_SOURCES.md)

| 类别 | 启动器 | 内容 |
| --- | --- | --- |
| 空杯搬运 | [三杯订单](cup_handling/play_franka_cup_orders.bat) | 按订单把三只空杯摆到同色托盘格 |
| 空杯搬运 | [随机摆杯演示](cup_handling/play_visual_cups.bat) | 使用顶视 RGB 定位杯子 |
| 空杯搬运 | [依次训练三个阶段](cup_handling/train_visual_cups.bat) | 视觉定位、条件重抓、传送带选杯 |
| 空杯搬运 | [持续训练抓偏恢复](cup_handling/train_adaptive_regrasp.bat) · [播放](cup_handling/play_adaptive_regrasp.bat) | 用新订单累积样本，学习在接触杯子前纠正抓取位置 |
| 空杯搬运 | [三杯独立方向训练](cup_handling/train_three_cup_directions.bat) · [用法](cup_handling/vision_training/THREE_CUP_DIRECTIONS.md) | 每杯从不同方向抓偏，逐杯测量纠偏距离、接触与放稳结果 |
| 空杯搬运 | [随机数量持续训练](cup_handling/train_random_cups.bat) · [玩法](cup_handling/vision_training/RANDOM_CUPS.md) | 生成 1–5 只杯子的新订单，在配对验证和测试中比较抓取策略 |
| 桌面分类 | [播放分筐投掷](tabletop_sorting/play_tabletop_sorting.bat) · [训练](tabletop_sorting/train_tabletop_sorting.bat) | Franka 按外形把 12 种物体投到圆筐或方筐 |
| 历史灌装 | [单杯灌装工位](cup_handling/play_franka_cup_cell.bat) | 回看之前的取杯、灌装和摆盘 |
| 空气曲棍球 | [视觉对战](air_hockey/play_franka_air_hockey_vision.bat) | 用 WASD 控制球拍与 Franka 对战 |
| 空气曲棍球 | [坐标对照版](air_hockey/play_franka_air_hockey.bat) | 使用仿真坐标跟踪球 |

新的空杯训练将模型和逐订单记录写入 SDK 下的 `training_lab/runs/cup_handling/`。运行验收条件和各演示参数见[空杯训练说明](cup_handling/vision_training/README.md)。
