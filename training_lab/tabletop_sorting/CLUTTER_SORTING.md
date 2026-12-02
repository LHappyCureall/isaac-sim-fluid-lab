# Franka 密排桌面分拣

场景有 18 种几何外形，每种提供大、小两个尺寸。顶视 RGB-D 相机根据轮廓与深度决定抓取位置和目标筐。最多四分之一物体起始摆在支撑件上方，松开后由 PhysX 计算滚动和接触。每次抓取前重新观察，隐藏的物体可以在上层移走后出现。

![16 件和 36 件基准测试的四张实际桌面](clutter_results_20261202.png)

## 在自己的机器开始

先按[空杯工位说明](../../projects/franka_cup_cell/README.md)准备 Panda 资产，并将 `ISAAC_SIM_ROOT` 指向装有 `python.bat` 的 Isaac Sim SDK。在仓库的 `training_lab/tabletop_sorting` 目录打开 PowerShell。首次克隆时先生成本地基准模型。近邻分类器运行时需要标注过的观测向量，这些向量随模型保存在训练机器上。

```powershell
$run = Join-Path $env:ISAAC_SIM_ROOT ("training_lab/runs/tabletop_sorting/clutter_bootstrap_" + (Get-Date -Format yyyyMMdd_HHmmss))
.\train_clutter_sorting.bat --out $run
if ($LASTEXITCODE -ne 0) { throw "基准训练未完成" }
& "$env:ISAAC_SIM_ROOT\python.bat" -B .\review_clutter_sorting.py $run
if ($LASTEXITCODE -ne 0) { throw "基准结果复核失败" }
if (!(Test-Path .\clutter_model.json)) { Copy-Item (Join-Path $run model.json) .\clutter_model.json }
```

已有本地模型时，直接运行以下命令。每次增量训练各跑一轮，省略种子会生成新桌。训练和配对测试记录保存在 SDK 的 `training_lab/runs/tabletop_sorting/`。

| 操作 | 命令 |
| --- | --- |
| 每桌随机 1–36 件，训练通用分拣 | `.\train_clutter_next.bat --count-range 1 36` |
| 每桌 5–12 件，缩短物理评测时间 | `.\train_clutter_next.bat --count-range 5 12` |
| 每桌固定 23 件，重新摆放 | `.\train_clutter_next.bat --count 23` |
| 查看当前策略的随机桌 | `.\play_clutter_sorting.bat --count-range 1 36` |

增量训练复用历史标签，每轮再采十桌，另用四桌验证视觉。随后将原策略与候选放到相同物理布局上比较。只有验证和独立测试的严格投放总数都增加、各测试件数组都没有退步，并满足错筐与邻件移动等条件，才会更新对应件数范围的策略。通过 `--benchmark --no-promote` 可以保留基准并跑完独立对照。

## 2026-12-02 配对测试

严格投放要求单件双指抬升、向正确筐动态松手、合格自由飞行和最终落稳。下表来自首轮 **1–36 件** 训练的独立测试，每一对使用同一布局。邻件移动按一次抓取中其他物体移动超过 10 mm 计次。

| 每桌件数 | 新桌数 | 严格投放，原 → 候选 | 错筐，原 → 候选 | 邻件移动事件，原 → 候选 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 1 → 1 | 0 → 0 | 0 → 0 |
| 10 | 1 | 10 → 10 | 0 → 0 | 1 → 0 |
| 13 | 1 | 11 → 10 | 1 → 1 | 0 → 0 |
| 36 | 2 | 60 → 62 | 5 → 2 | 31 → 5 |

候选在密排桌上较少碰动邻件。13 件组出现退步，原模型继续使用。本轮复核了 367 次抓投；较早的固定 16、36 件增量对照复核了 373 次。两轮的验证与独立测试成绩分开记录。[精选 JSON](../../results/clutter_sorting_20261202.json)

同日晚间又抽取十张新桌，得到 156 个可靠相机观测。1、31、36 件三张验证桌上，严格投放从 51/68 增到 54/68，邻件移动事件从 18 次降到 6 次；错筐从 4 件增到 5 件，31 件桌的严格投放从 25 件降到 23 件。本轮在验证阶段结束，独立测试共 0 桌，默认模型继续使用。三种策略合计复核了 208 次抓投。
