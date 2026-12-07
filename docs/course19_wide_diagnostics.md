# Course 19 大范围排查启动说明

在训练存档匹配的仓库版本中运行。使用服务器上原有的 Python 与 PyTorch CUDA 环境。源目录应包含 `launch.json`、`last_accepted.pt` 和 `last.pt`。如果已有 2026-12-07 宽面板结果，按照[历史存档指南](legacy_experiments.md#course-19-旧存档)从旧版本补齐缺失的场景。

```bash
source_run=runs/course19_65/seed_71
out=runs/course19_wide_20261207
mkdir -p "$out"
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_course19_diagnostics.py trim \
  --run-dir "$source_run" --out "$out/smoke" --device cuda --smoke
```

冒烟结果用于检查 CUDA、存档加载和输出结构。正式实验默认使用完整回合。三项实验分别使用新的场景种子，结果写入不同目录。

| 入口 | 范围 | 对照与主要输出 |
|---|---|---|
| `panel` | 前 40 关中的 34 个协作跟随或时序跟踪关。每关 4 个种子，每种子 32 回合 | 两个冻结学生与轨迹 PD。延迟关另外评估时间对齐 PD。逐关输出成功数、配对成败、最差一成 P95 和末段误差 |
| `trim` | 12.5、15、20、25、27.5、30 m/s 直线跟踪。每关 4 个种子，每种子 32 回合 | 两个冻结学生和轨迹 PD 使用同一批场景，分别测试原始启动与配平启动。配平只涉及初始姿态、推力与角速度。记录第 3–6 秒与末 5 秒的超差时长 |
| `fork` | 从第 39 关晋级模型出发。默认 4 轮，固定评估 12.5、15、20、27.5、30 m/s 和未见航线加风 | 共同 DAgger 权重分出纯 DAgger、随机旧关 PPO 和固定旧关配额 PPO。保存阶段评估、预算和候选检查点 |

## 启动

清理版的新存档可用下列批处理命令在单卡上依次运行配平、分流和宽面板。日志追加到输出目录下的三个 `.log` 文件，任一阶段报错时脚本返回该阶段的退出码。

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh "$source_run" "$out" cuda
```

多卡时可以给三项实验分配不同的可见设备。单卡时可以先跑 `trim` 和 `fork`，最后启动 `panel`。以下示例使用 GPU 0，逐条运行。

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_course19_diagnostics.py trim \
  --device cuda --run-dir "$source_run" --out "$out/trim" \
  > "$out/trim.log" 2>&1

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_course19_diagnostics.py fork \
  --device cuda --run-dir "$source_run" --out "$out/fork71" --seed 71 --rounds 4 \
  > "$out/fork71.log" 2>&1

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_course19_diagnostics.py panel \
  --device cuda --run-dir "$source_run" --out "$out/panel" \
  > "$out/panel.log" 2>&1
```

要让单个任务在 SSH 断开后继续，可在命令前加 `nohup`、末尾加 `&`，或在 `tmux` 中运行。冻结评估的已完成种子会复用。`fork` 复用共同 DAgger 阶段和已完成的 PPO 组，中断时从共同权重重新跑未完成组。

`panel` 和 `trim` 支持 `--courses` 指定关名，`--episodes` 指定每种子回合数，`--seeds` 指定场景种子。多卡并行同一个 `panel` 时，为各进程传入相同参数与输出目录，并分别追加 `--shard 1/2`、`--shard 2/2`。各分片结束后用默认 `--shard 1/1` 调用一次汇总。分片写入按关卡和种子拆开的记录。

## 阅读分流与挑选候选

`dagger_only.pt` 是两个 PPO 组共同的起点，已使用相同的 DAgger 数据和拟合。随后每轮先用 30 m/s 当前关训练一次，再用一个已学直线跟踪关训练一次。随机组从第 30–39 关的十个直线速度关随机抽取一个旧关。固定配额组在四轮内各训练一次 12.5、15、20、27.5 m/s。两组的计划环境数、回合时长和每轮更新顺序相同。实际有效样本数和 Actor 更新量由 `comparison.json` 中的 `budgets` 记录。这是对采样方式的定向消融，原始课程运行还包括其他任务类别。

`dagger_only.json` 包含拟合前后成绩。`ppo_random.json` 和 `ppo_quota.json` 中的 `after_current`、`after_old` 分别表示当前关更新后和旧关更新后的成绩。先看 12.5–20 m/s 的配对成功数和末 5 秒沿航线误差，再看 27.5–30 m/s 的收益能否保住。未见航线加风继续单看最差一成回合。若某组实际采样量或 Actor 更新量差距很大，应结合提前终止数和 KL 停止次数解释。

入选权重可在新场景上做全范围比较。以下路径假定固定配额组入选。

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_course19_diagnostics.py panel \
  --device cuda --run-dir "$source_run" --out "$out/confirmation" \
  --candidate "$out/fork71/ppo_quota.pt" \
  --seeds 531401 531402 531403 531404
```

用 `--seed 171` 或 `--seed 271` 配合独立的 `--out` 重复分流，可以检查同一存档下对训练随机性的敏感性。独立从头训练的模型另行检验。汇总入口是每项实验的 `comparison.json`。需要进一步诊断时可同时保留 `rounds/` 和阶段 JSON。
