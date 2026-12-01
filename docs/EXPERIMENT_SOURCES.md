# 按实验找启动器、Python 和场景

在 Windows 上，BAT 负责启动 SDK 和传入参数。Python 实现控制或生成场景。USDC 是 OpenUSD 的二进制场景层，可保存几何、物理属性和动画采样。打开导出的单次击球回放时，看到的是记录下来的球路；要用键盘对战，请运行视觉对战 BAT。

| 实验 | 运行或控制 | 生成场景或回放 |
| --- | --- | --- |
| 空气曲棍球 | [视觉对战 BAT](../training_lab/air_hockey/play_franka_air_hockey_vision.bat) · [玩家控制](../projects/franka_air_hockey/play_hockey.py) | [将已记录的一击导出为 USDC](../projects/franka_air_hockey/export_hockey.py) |
| 空杯搬运 | [订单 BAT](../training_lab/cup_handling/play_franka_cup_orders.bat) · [订单源码](../projects/franka_cup_orders/run_order.py) · [视觉训练](../training_lab/cup_handling/vision_training/train.py) | [实验说明](../training_lab/cup_handling/vision_training/README.md) |
| 水滴与水冠 | [水冠三模式](../droplet_milkcrown_newton_view.py) · [表面渲染](../droplet_milkcrown_newton_surface.py) | [水滴实验脚本](../projects/droplet_impact_pilots) |
| 定量倒水 | [40 mL 手动演示](../robot_target_volume_40ml.py) · [精密版](../robot_target_volume_precision.py) | [训练入口](../train_target_volume_policy.py) |
| 输送带分装 | [输送带工况](../projects/pour_policy_conveyor) | [生成场景](../projects/pour_policy_conveyor/make_line_scene.py) |
| 桌面精细操作 | [Franka 工况](../projects/franka_precision_pilots/franka_precision_pilots.py) | [导出回放](../projects/franka_precision_pilots/replay_precision_pilots.py) |
| 海底铺缆 | [铺缆项目](../projects/cable_lay_gully) | [随机礁场景](../projects/cable_lay_gully/build_random_open.py) |

工作站的 `training_lab/FILES.md` 还列有本机的原始场景路径，供 Isaac Sim 的 **File → Open** 使用。SDK 场景有时会引用同目录或其他目录下的资产。
