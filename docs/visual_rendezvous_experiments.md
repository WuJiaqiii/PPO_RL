# 视觉交会教师/BC 实验批次

本文件对应 2026-12 的教师与 BC 诊断实验。所有新实验使用独立输出目录，不要覆盖旧的 `runs/visual_rendezvous/seed_71`。

## 配置清单

| 配置 | 教师 | 流程 | 用途 |
|---|---|---|---|
| `20_visual_ctbr_12.yaml` | visual_pd | BC+PPO，12 关 | 旧基线 |
| `21_visual_ctbr_16.yaml` | visual_pd | BC+PPO，16 关 | v2 基线 |
| `22_goal_teacher_16.yaml` | goal_pd（真值目标，无风阻补偿） | BC+PPO | 真值教师 T1 |
| `23_goal_teacher_privileged_16.yaml` | goal_pd + 真值风/阻力 | BC+PPO | 特权教师 T2 |
| `24_visual_bc_only_16.yaml` | visual_pd | BC-only，8×1024 | 教师/BC 对照 T0 |
| `25_goal_bc_only_16.yaml` | goal_pd T1 | BC-only，8×1024 | 教师/BC 对照 T1 |
| `26_goal_priv_bc_only_16.yaml` | goal_pd T2 | BC-only，8×1024 | 教师/BC 对照 T2 |
| `27_goal_bc_only_norm_off_16.yaml` | goal_pd T1 | BC-only，归一化关闭 | 归一化消融 |
| `28_goal_bc_only_budget3_16.yaml` | goal_pd T1 | BC-only，3×512 | BC 预算消融 |
| `29_visual_bcppo_8x1024_16.yaml` | visual_pd | BC 8×1024 → PPO | 当前最有希望的组合 |
| `30_goal_dagger_only_16.yaml` | goal_pd T1 | BC 8×1024 → DAgger-only | 验证学生状态纠正 |
| `31_visual_bc_only_norm_off_16.yaml` | visual_pd | BC-only，归一化关闭 | 视觉教师归一化对照 |
| `32_goal_bcppo_8x1024_16.yaml` | goal_pd T1 | BC 8×1024 → PPO（BC 未达标也继续） | goal 教师 PPO 对照 |

BC-only 配置的 `bc_require_target: true`：BC 未达到 0.5 时状态为 `bc_gate_not_met`，不会进入 PPO。达标时状态为 `bc_only_complete`。

## Batch 1：BC-only 教师/归一化/预算筛选

只跑第 1、2 关，输出目录按配置区分：

```bash
for name in \
  24_visual_bc_only_16 \
  25_goal_bc_only_16 \
  26_goal_priv_bc_only_16 \
  27_goal_bc_only_norm_off_16 \
  28_goal_bc_only_budget3_16
do
  out="runs/visual_rendezvous_exp/bc/${name}"
  python -u scripts/run_visual_rendezvous.py train \
    --experiment "configs/visual_rendezvous/${name}.yaml" \
    --seed 71 --device cuda --through-level 2 --out "$out"

  python -u scripts/run_visual_rendezvous.py evaluate \
    --experiment "configs/visual_rendezvous/${name}.yaml" \
    --checkpoint "$out/last.pt" \
    --split development --levels 1,2 --device cuda \
    --out "$out/evaluation"
done
```

查看结果：

```bash
python - <<'PY'
import json, pathlib
for p in pathlib.Path("runs/visual_rendezvous_exp/bc").glob("*/progress.json"):
    d = json.load(p.open())
    print(p.parent.name, d["status"], "bc=", d["bc_completed"], "reached=", d["bc_target_reached"])
    for c in d["bc_checks"]:
        dev = c["development"]
        gap = c["dagger"][0]
        print(" ", c["level"], c["name"], "r1", c["round"], "succ", dev["success_rate"], "bnd", dev["boundary_exits"], "gap", gap["action_gap_mse"])
PY
```

## Batch 2：BC + PPO 教师对照

只选 Batch 1 表现最好的教师。以下命令跑真值教师和特权教师的前两关：

```bash
for name in 22_goal_teacher_16 23_goal_teacher_privileged_16
do
  out="runs/visual_rendezvous_exp/ppo/${name}"
  python -u scripts/run_visual_rendezvous.py train \
    --experiment "configs/visual_rendezvous/${name}.yaml" \
    --seed 71 --device cuda --through-level 2 --out "$out"

  python -u scripts/run_visual_rendezvous.py evaluate \
    --experiment "configs/visual_rendezvous/${name}.yaml" \
    --checkpoint "$out/last.pt" \
    --split development --levels 1,2 --device cuda \
    --out "$out/evaluation"
done
```

`22/23` 默认 `bc_require_target: true`。如果 BC 未达标，训练会停在 `bc_gate_not_met`，不会跑 PPO；此时应回到 Batch 1 调整 BC，而不是继续课程。

## Batch 3：课程平滑验证

Batch 2 选出最优教师后，用相同教师跑前 4 关：

```bash
CONFIG=configs/visual_rendezvous/22_goal_teacher_16.yaml
OUT=runs/visual_rendezvous_exp/curriculum/goal_teacher
python -u scripts/run_visual_rendezvous.py train \
  --experiment "$CONFIG" --seed 71 --device cuda --through-level 4 --out "$OUT"
python -u scripts/run_visual_rendezvous.py evaluate \
  --experiment "$CONFIG" --checkpoint "$OUT/last.pt" \
  --split development --levels 1,2,3,4 --device cuda --out "$OUT/evaluation"
```

通过标准建议：

- 第 1 关 ≥ 0.95；
- 第 2、3 关 ≥ 0.90；
- 第 4 关 ≥ 0.85；
- 边界/包线停止为 0；
- 旧关下降 ≤ 2/64。

## Batch 4：旧课保留（暂缓）

等前 3 批确认 BC/PPO/课程有效后再做，不在当前代码中改动 `retention_envs`。

## 评估口径

- `--levels 1,2` 只评估指定课程；
- `development` 用于筛选，`holdout` 用于最终报告；
- BC-only 检查点用 `last.pt`，没有 `last_accepted.pt`；
- 教师标签可以来自 `goal_pd`，但 Actor 始终只接收视觉检测特征；
- `goal_pd` 评估基线仍是非特权上界，不能与特权教师训练等价。

## Batch 1b：BC-only 之后的四组关键补充

### 29：visual BC → PPO（优先）

```bash
CONFIG=configs/visual_rendezvous/29_visual_bcppo_8x1024_16.yaml
OUT=runs/visual_rendezvous_exp/ppo/visual_bc8x1024

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py train \
  --experiment "$CONFIG" --seed 71 --device cuda \
  --through-level 2 --out "$OUT"

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py evaluate \
  --experiment "$CONFIG" --checkpoint "$OUT/last.pt" \
  --split development --levels 1,2 --device cuda \
  --out "$OUT/evaluation"
```

### 30：goal BC → DAgger-only

```bash
CONFIG=configs/visual_rendezvous/30_goal_dagger_only_16.yaml
OUT=runs/visual_rendezvous_exp/dagger/goal

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py train \
  --experiment "$CONFIG" --seed 71 --device cuda \
  --through-level 2 --out "$OUT"

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py evaluate \
  --experiment "$CONFIG" --checkpoint "$OUT/last.pt" \
  --split development --levels 1,2 --device cuda \
  --out "$OUT/evaluation"
```

`dagger_only` 第一轮 β=1，之后按 0.85^r 衰减并保留 0.15 下限；没有 PPO。

### 31：visual BC-only，归一化关闭（对照）

```bash
CONFIG=configs/visual_rendezvous/31_visual_bc_only_norm_off_16.yaml
OUT=runs/visual_rendezvous_exp/bc/visual_norm_off

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py train \
  --experiment "$CONFIG" --seed 71 --device cuda \
  --through-level 2 --out "$OUT"

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py evaluate \
  --experiment "$CONFIG" --checkpoint "$OUT/last.pt" \
  --split development --levels 1,2 --device cuda \
  --out "$OUT/evaluation"
```

### 32：goal BC → PPO（即使 BC 未达标也继续）

```bash
CONFIG=configs/visual_rendezvous/32_goal_bcppo_8x1024_16.yaml
OUT=runs/visual_rendezvous_exp/ppo/goal_bc8x1024

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py train \
  --experiment "$CONFIG" --seed 71 --device cuda \
  --through-level 2 --out "$OUT"

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py evaluate \
  --experiment "$CONFIG" --checkpoint "$OUT/last.pt" \
  --split development --levels 1,2 --device cuda \
  --out "$OUT/evaluation"
```

## 结果优先看什么

1. `progress.json` 的 `status`；
2. `bc_checks` 的 success / boundary / action_gap；
3. `checks` 中 PPO 的 `mean_bc_loss`、`mean_critic_loss`；
4. `evaluation/comparison.json` 的 student / visual_pd / goal_pd 配对结果。
