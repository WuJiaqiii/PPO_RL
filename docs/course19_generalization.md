# Course 19 高速与扰动泛化实验

上一批结果中，30 m/s 直线关对启动配平敏感，12.5–20 m/s 三个旧关的失分则在配平后持续存在。新实验保持原始启动、课程评分和动力学设定，比较不同训练数据覆盖及旧课复习对持续跟踪的影响。初始化本身的效果可继续用原诊断的 `trim` 入口测量。

## 实验设计

每个训练种子从同一 `last_accepted.pt` 的模型参数开始，重新初始化优化器，在低扰动课程上采集一份按课程近似均衡的 DAgger 回放。冻结源模型和这份共享 DAgger 权重都参加对照。

| 分组 | 每轮训练 |
| --- | --- |
| `ppo_calm` | 在 12.5、15、20、27.5、30 m/s 直线锚点和低扰动对照航线上继续 PPO |
| `ppo_diverse` | 按相同顺序和预算保留速度锚点，将四个低扰动训练块分别替换为 20 m/s 单风、20 m/s 单延迟、曲线加风、转弯加风 |
| `ppo_rehearsal` | 使用与 `ppo_diverse` 相同的课程与场景种子，每轮末从固定的 12.5、15、20 m/s DAgger 标签池做 8 次低学习率监督更新 |

PPO 增量只使用当前策略采到的轨迹。监督复习只更新 Actor，并记录独立的更新数。默认每组跑 4 轮，每轮 9 个训练块，每块 32 个环境。两组之间的提前终止或 KL 停止会改变实际有效转移和优化步数，报告会列出这些差异。

冻结评估默认覆盖 19 关，每关 4 个新场景种子、每种子 16 回合。每个模型与轨迹 PD 使用同一批初始场景，带延迟的关也评估时间对齐 PD。联合扰动、部分变速和弯道以及随机长航线对本批分流留出，源模型的历史训练经历仍由原存档决定。19 关均为仿真航线跟踪或编队跟随。

## CUDA 启动

在清理分支根目录、CUDA 版 PyTorch 环境中运行。源目录需含 `launch.json` 和 `last_accepted.pt`，并已通过用于复习的 12.5、15、20 m/s 锚点。当前版本和已验证的旧版 Course 19 存档均可作为新实验的权重起点。

```bash
source_run=runs/course19_65/seed_71

CUDA_VISIBLE_DEVICES=0 bash run.sh generalize \
  "$source_run" runs/course19_generalization_smoke cuda --smoke --training-seeds 71

CUDA_VISIBLE_DEVICES=0 nohup bash run.sh generalize \
  "$source_run" runs/course19_generalization cuda \
  > course19_generalization.log 2>&1 &
```

正式默认依次使用 71、171、271 三个分流种子。它们共用同一个源存档，衡量分流更新的随机性。多卡并行时，为每个进程传入单独的 `--training-seeds`、`CUDA_VISIBLE_DEVICES` 和输出目录。使用原命令和原输出目录可继续运行，程序复用已完成的训练轮和评估单元。

`--experiment` 可指定一份实验配置。默认配置位于 [19_generalization_v1.yaml](../configs/task_conditioned/19_generalization_v1.yaml)。更换配置、设备类型、PyTorch 版本或种子列表时使用新的输出目录。冒烟输出中的回合被缩短，只用于检查执行与产物。若旧版 CUDA 冒烟在预热前的评分阶段报过设备不一致，拉取修复后将输出设为新目录（如 `runs/course19_generalization_smoke_cuda_fixed`），继续使用原来的源存档。旧冒烟目录写入的清单记录了当时的代码指纹。

## 读结果

- 根目录的 `comparison.json` 按分流种子列出各评估组的结果。每个 `seed_*/comparison.json` 有逐关成功数、配对新增和丢失成功数、最差一成回合的航迹误差 P95 均值、约束失败数和实际更新量。
- 对比 `ppo_diverse` 与 `ppo_calm` 时先看留出的联合干扰和长航线，再看单干扰探针。若只在训练出现过的探针上提高，证据支持训练场景内的收益。
- 对比 `ppo_rehearsal` 与 `ppo_diverse` 时同时查看三个中速旧关以及 27.5 和 30 m/s。关注三个分流种子都能保住的改善，并逐关检查边界退出和约束停止。
- `courses_scored` 表示组内各控制器的覆盖数。时间对齐 PD 只参加有延迟的关，和其他方法直接比较时使用逐关成绩。
- 结果的原始单元和权重分别在 `evaluation/` 与 `seed_*/`。每轮各滚动段的预算保存在 `seed_*/*_rounds.json`，用于复核实际发生的训练量。
