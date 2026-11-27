# PPO RL 无人机仿真实验

用 PyTorch 批量仿真训练三维期望速度策略。默认策略频率为 50 Hz，几何内环和物理积分为 1 kHz。实验入口用于训练、冻结评估及顺序课程迁移。

## 安装与检查

在仓库根目录执行，使用 Python 3.10 或以上版本。

```bash
python -m pip install -e .
python -m unittest discover -s tests
```

## 训练和评估

从零生成 2 米速度基线并评估初始化、最佳和最新模型。使用 `DEVICE=cpu` 可以在 CPU 上运行同一入口。

```bash
DEVICE=cuda SEEDS=42 PPO_STEPS=20000000 bash scripts/run_rescue.sh
```

冻结评估和配对参考控制器实验使用训练生成的模型。

```bash
python scripts/rescue.py evaluate --device cuda \
  --checkpoint runs/baseline/velocity_50hz_2m/seed_42/checkpoints/best.pt \
  --out runs/evaluation.json

python scripts/challenge.py --device cuda \
  --checkpoint runs/baseline/velocity_50hz_2m/seed_42/checkpoints/best.pt \
  --scenarios baseline singer_a05 --out runs/challenge
```

训练结果放在 `runs/`。`latest.pt` 用于相同配置下续训，`--init-from` 用于兼容任务之间的 actor 迁移。训练、评估和续训统一使用本版生成的 `pursuit-velocity-checkpoint-v1` 权重。

## 配置与课程

| 配置 | 用途 |
|---|---|
| `configs/rescue/velocity_50hz_2m.json` | 可运行的基线训练。JSON 设置 PPO 和控制频率，引用 YAML 设置动力学、任务和奖励。 |
| `configs/rescue/plan.json` | 可运行的九阶段仿真课程。先用同一 seed 生成基线，再用 `scripts/curriculum.py` 做阶段迁移和基础任务回归。 |
| `configs/flight_curriculum.yaml` | 14 阶段、28 个难度档的课程设计。统一定义悬停、航线、运动目标、采样配比和晋级条件。 |

```bash
bash scripts/run_curriculum.sh --device cuda --seeds 42 \
  --phases 01_singer_05 02_singer_1 --physics-steps 327680 \
  --out runs/curriculum_smoke

python scripts/validate_flight_curriculum.py
```

14 阶段 YAML 已有独立结构校验。完整训练需要将统一任务观测、驻留与航点判定、速度模长约束和混合采样接入仿真。现有九阶段运行入口读取 `configs/rescue/plan.json`。
