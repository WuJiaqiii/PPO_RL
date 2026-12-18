# PPO RL 无人机仿真实验

[Batch09 检测框尺寸偏差鲁棒性实验](docs/batch09_zh.md)

[Batch08 跨任务复习、组合扰动与视觉敏感性实验](docs/batch08_zh.md)

[Batch07 扰动泛化、课程保留和低速跟拍实验指南](docs/batch07_zh.md) · 支持 CUDA 训练、阶段交叉评估和断点续训。

Course 19 使用任务条件化的观测与奖励，把协作跟随、首次交会和持续航迹跟踪纳入同一套课程。DAgger 在训练阶段使用 PD 教师，PPO 更新学生策略。冻结评估分别运行学生与适用的 PD 基线，并保存逐回合配对结果。

## 安装与检查

在仓库根目录使用 Python 3.10 或以上版本。GPU 训练需要 CUDA 版 PyTorch。

```bash
python -m pip install -e '.[curriculum]'
python -m unittest discover -s tests
experiment=configs/task_conditioned/19_dagger_ppo_65.yaml
python scripts/run_task_conditioned_curriculum.py validate --experiment "$experiment"
python scripts/run_task_conditioned_curriculum.py smoke --experiment "$experiment" \
  --device cpu --out runs/course19_clean_smoke
```

## 训练与冻结评估

在新目录中从头训练。每个训练种子使用独立输出目录。

```bash
run=runs/course19_clean/seed_71
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_task_conditioned_curriculum.py train \
  --experiment "$experiment" --seed 71 --device cuda --out "$run"

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_task_conditioned_curriculum.py evaluate \
  --experiment "$experiment" --checkpoint "$run/last_accepted.pt" \
  --split holdout --device cuda --out "$run/evaluation"
```

同一代码和配置下，给训练命令加 `--resume` 可从上次保存的轮次继续。每关晋级存档在 `last_accepted.pt`，最近训练状态在 `last.pt`。旧存档的续训、评估和未完成诊断使用[历史版本与存档指南](docs/legacy_experiments.md)中的匹配版本。

## 诊断与其他入口

下一批高速与强扰动泛化实验从同一 Course 19 晋级权重分流，运行方式和判读见[泛化实验说明](docs/course19_generalization.md)。

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh generalize "$run" runs/course19_generalization cuda
```

配平、旧关采样分流和冻结宽面板使用原诊断入口。

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh "$run" runs/course19_clean_diagnostics cuda
```

| 需要做什么 | 入口 |
| --- | --- |
| 查看 59/65 关配置、教师与评估角色、奖励及独立评估 | [Course 19 课程设计与运行指南](docs/task_conditioned_curriculum.md) |
| 查看冻结宽面板、配平和训练分流，或者只运行其中一项 | [Course 19 诊断指南](docs/course19_wide_diagnostics.md) |
| 找旧实验命令、旧存档的处理方法，以及 V2 回放、PN、Rescue 和精度课程入口 | [历史版本与存档指南](docs/legacy_experiments.md) |

## 视觉交会（CTBR）

固定/运动目标交会的新入口：Actor 只看单目检测特征和延迟自身状态，Critic 看真实目标等特权状态，动作直接是四通道 CTBR；飞行器仍是 1 kHz 归档动力学。课程为原固定交会 6 关 + 运动交会 6 关。

```bash
python scripts/run_visual_rendezvous.py validate \
  --experiment configs/visual_rendezvous/20_visual_ctbr_12.yaml
python scripts/run_visual_rendezvous.py smoke --device cpu --out runs/vr_smoke
```

训练/评估说明见[视觉交会指南](docs/visual_rendezvous.md)。该入口使用检测器特征，不是图像端到端 RL；目标尺寸视为已知，初始偏航对准目标。

v2 修正版使用 16 关平滑课程、先 BC 后 PPO、Critic 预训练、失败惩罚 cap、奖励缩放和观测归一化。教师/BC 多批次实验配置与启动命令见[视觉交会实验批次](docs/visual_rendezvous_experiments.md)；当前优先入口是 `29_visual_bcppo_8x1024_16.yaml`（visual BC→PPO）和 `30_goal_dagger_only_16.yaml`（goal DAgger-only）。

```bash
python scripts/run_visual_rendezvous.py validate \
  --experiment configs/visual_rendezvous/21_visual_ctbr_16.yaml
```
