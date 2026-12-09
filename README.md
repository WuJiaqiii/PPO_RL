# PPO RL 无人机仿真实验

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

## 单目视觉取景

固定位置的仿真台架支持课程晋级、图像居中 PD、对称与非对称 PPO 和离线检测校验。[视觉课程与运行说明](docs/visual_framing.md)

联合仿真新增预设航线 Actor、独立相机取景对照和实拍检测离线回放。[联合实验说明](docs/joint_framing.md)
