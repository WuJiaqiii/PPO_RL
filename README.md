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
| `configs/rescue/precision_plan.json` | 从同一 2 米基线开始的精度课程，依次使用 1 米、75 厘米和 50 厘米判定半径。 |
| `configs/flight_curriculum.yaml` | 14 阶段、28 个难度档的课程设计。统一定义悬停、航线、运动目标、采样配比和晋级条件。 |

```bash
bash scripts/run_curriculum.sh --device cuda --seeds 42 \
  --phases 01_singer_05 02_singer_1 --physics-steps 327680 \
  --out runs/curriculum_smoke

python scripts/validate_flight_curriculum.py
```

14 阶段 YAML 已有独立结构校验。完整训练需要将统一任务观测、驻留与航点判定、速度模长约束和混合采样接入仿真。现有九阶段运行入口读取 `configs/rescue/plan.json`。

## 精度课程

使用同种子的 2 米基线 `best.pt` 启动。三档沿用直线目标、10–30 米初距、0–5 m/s 初速、40 秒截止和原奖励。每档继承上一档入选的 actor，并同时验证当前半径和原 2 米任务。

```bash
bash scripts/run_curriculum.sh \
  --plan configs/rescue/precision_plan.json \
  --baseline-root runs/baseline/velocity_50hz_2m \
  --device cuda --seeds 42 --physics-steps 4000000 \
  --out runs/curriculum_precision
```

课程汇总写入 `runs/curriculum_precision/curriculum_summary.json`。默认要求当前档和 2 米回归的成功率均至少为 95%，并限制 2 米回归的含超时平均耗时。完成后可在相同的独立评估种子下比较原基线与最终模型，使用 `scripts/rescue.py evaluate --capture-radius 0.5` 统一评估半径。

## 协作飞行 V2

[52 档课程](configs/cooperative_flight_curriculum_v2_3km_30mps.yaml)在 3 km 场地保留原有 29 档，并追加最高参考速度为 30 m/s 的单机航线。高速档为学生和 PD 使用各自配置的水平动作缩放。历史模型的对照评估使用检查点原有的动作缩放。

在仓库根目录运行，需要 Python 3.10 或以上、Git，以及服务器归档中的历史检查点 `runs/route_delay_robustness_20261130/full/retained_policy.pt`。检查点在其他位置时，可以用 `--reference /path/to/retained_policy.pt` 指定同一文件。运行器会核对 YAML 中的 SHA-256。

```bash
python -m pip install -e .

python -u scripts/run_cooperative_v2.py --smoke \
  --out runs/cooperative_v2_smoke

python -u scripts/run_cooperative_v2.py --from-scratch --seeds 71 171 271 \
  --out runs/cooperative_v2_3km_30mps
```

三个种子各自从随机学生权重开始，执行教师示范和学生轨迹重标。监督更新默认使用 CPU。历史检查点提供模型参数配置并参加冻结对照。输出目录需为新路径。训练达到阶段预算仍未通过验收时，会保存最后通过的权重并停止该种子的推进。进度见 `summary.json` 和 `seed_*/progress.json`。跑完 52 档的种子会进入独立终验，结果写到 `seed_*/study_results.json`。

### CUDA 监督更新

在 CUDA 版 PyTorch 环境中，使用 `--fit-device cuda` 把 actor 的监督更新放到 GPU。动力学积分、轨迹采样和评估在 CPU 上运行。每轮监督更新完成后，权重会同步回 CPU actor。

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_cooperative_v2.py --smoke \
  --fit-device cuda --out runs/cooperative_v2_cuda_smoke

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_cooperative_v2.py --from-scratch \
  --fit-device cuda --seeds 71 --out runs/cooperative_v2_cuda_seed71
```

CUDA 检查应返回 `True`。通过 `CUDA_VISIBLE_DEVICES` 选择显卡。要将三个种子分配到多张 GPU，可分别运行三个命令，每个命令选择一张卡、一个种子和独立的输出目录。使用 `--seeds 71 171 271` 会在同一可见设备上并发运行三个训练进程。所选设备记录在 `launch.json`。

### 扩大单个种子的训练批量

以下示例每轮采集 640 个回合，是默认 80 个回合的 8 倍。GPU 每次监督更新最多使用 32,768 条样本，每轮执行 256 次监督更新。增大批量后，实际批量仍受这一轮可用样本数限制。

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_cooperative_v2.py --from-scratch \
  --fit-device cuda --seeds 71 \
  --rollout-episodes 640 --fit-batch-size 32768 --fit-updates-per-round 256 \
  --out runs/cooperative_v2_cuda_seed71_large
```

将输出指向新目录。每个种子的日志会逐轮记录样本数、实际批量、采样与拟合耗时，以及 PyTorch 张量显存峰值。进程总显存以 NVIDIA 工具报告为准。采样和评估仍在 CPU 上执行。

### 冻结复测卡住的档位

使用种子目录里的 `progress.json` 和 `last_accepted.pt` 评估卡住的档位及旧课锚点。

```bash
python -u scripts/evaluate_cooperative_v2_entry.py \
  --run-dir runs/cooperative_v2_cuda_seed71_large/seed_71 \
  --out runs/cooperative_v2_seed71_frozen_entry.json
```

开发集沿用原场景和已通过旧档的回归基准。确认集默认使用新种子 `319501 319502`，旧档采用绝对成功率和安全门槛。两组都通过时，报告的 `passes_frozen_entry_check` 为 `true`。确认集也保留旧档航迹误差，供后续补训做同场景对照。此评估在 CPU 上运行，直接读取 `last_accepted.pt` 里的模型与动作配置。训练时用了不同的 YAML 时，追加 `--config` 并指定该次运行保存的 `curriculum.yaml`。

在冻结复测命令中追加 `--compare-pd`，即可让名义 PD 控制器在同一批卡点场景上参加对照。PD 使用参考加速度前馈和位置、速度反馈。结果在开发集和确认集的 `pd_baseline` 中记录，包括成功率、安全停止和配对的单回合航迹 P95 差值。配对差值为 actor 减去 PD。原准入判定沿用学生和旧课的门槛。

### 续跑完整课程并与 PD 对比

在已通过上一档并卡住的种子目录上续跑。可用 `--entry-report` 指定该权重通过的冻结复测报告。续跑入口会核对配置、权重和原门槛。没有提供报告时，会重新做入档复测。

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/continue_cooperative_v2.py \
  --run-dir runs/cooperative_v2_cuda_seed71_large/seed_71 \
  --entry-report runs/cooperative_v2_seed71_frozen_entry.json \
  --fit-device cuda \
  --out runs/cooperative_v2_seed71_full_pd
```

此入口先用开发集和确认集评估冻结权重。需要补训时，默认每轮采集 160 回合、最多 8,192 条样本每批、64 次监督更新，每 4 轮检查一次。已通过档的回放每轮保护直接上一档，并轮换更早的已通过锚点。历史参考检查点沿用配置路径，可用 `--reference` 指定同一文件的其他位置。

所有 52 档通过后，冻结最终 actor，用预留的终验种子比较 actor、名义 PD 和历史策略。每种方法每档 128 回合。配对报告写入 `pd_comparison.json`，完整终验和旧课回归写入 `study_results.json`，逐回合结果在 `holdout_cases/`。某档在预算内无法通过时，进度记录 `stopped_at_gate`，同时保留上一次准入的 `last_accepted.pt`。

### 第 30 档三组优化对照

从停在 `speed_straight_05` 的 V2 种子目录启动。三组都使用相同的开发场景和新确认种子，评估候选、来档权重与名义 PD，并检查已通过档的回归。新增入口仅执行本档实验，结果和权重保存到各自的输出目录。

| 配置 | 实验内容 |
|---|---|
| `01_protected_replay.json` | 原动作接口与原模仿学习预算，每轮至少 12 个回合固定给 `line_joint`。 |
| `02_action_context.json` | 保持轮转回放，向 25 维观测追加 3 个动作缩放上下文。扩展权重时保留原网络输出。 |
| `03_pd_residual_ppo.json` | 名义 PD 提供基础速度，PPO 只训练模长不超过 0.5 m/s 的速度修正。确定性策略从零修正起步。 |

```bash
run=runs/cooperative_v2_seed71_full_pd

python -u scripts/run_cooperative_ablation.py \
  --experiment configs/cooperative_ablations/01_protected_replay.json \
  --baseline --run-dir "$run" --out runs/ablation_00_baseline

for name in 01_protected_replay 02_action_context 03_pd_residual_ppo; do
  python -u scripts/run_cooperative_ablation.py \
    --experiment "configs/cooperative_ablations/$name.json" \
    --run-dir "$run" --out "runs/ablation_$name"
done
```

`--baseline` 用同一训练预算和种子跑原模仿流程，两组模仿实验可以共用这份对照。模仿实验可追加 `--fit-device cuda`，历史参考检查点在其他位置时追加 `--reference`。残差 PPO 在 CPU 上运行。三个配置都能加 `--smoke` 做小批量接口检查，使用新输出目录。冒烟测试直接使用输入检查点里的模型设置，跳过完整对照评估。

`comparison.json` 记录新档的候选与 PD 配对结果，以及各旧档回归和双组门槛。`candidate.pt` 保存实验模型，`training.json` 记录实际更新预算。两组模仿实验使用相同预算，残差 PPO 使用独立的在线采样预算。

### 用动作缩放入观测策略继续第 30 档

将通过对照的 `02_action_context` 候选接入原 V2 续跑。启动时检查候选与第 29 档源检查点及课程配置是否匹配，再用候选实际权重复测第 30 档和旧档。确认集的旧档误差与第 29 档原策略在同一批场景上的结果比较。两组门槛通过后保存 28 维检查点，从第 31 档继续。

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/continue_cooperative_v2.py \
  --run-dir runs/cooperative_v2_seed71_full_pd \
  --action-context-candidate runs/ablation_02_action_context/candidate.pt \
  --fit-device cuda \
  --out runs/cooperative_v2_seed71_context_full_pd
```

沿用原 V2 YAML 和历史参考检查点。历史检查点在其他位置时追加 `--reference`。迁移结果和候选校验值写入 `migration.json`。后续使用与 02 对照相同的确认种子，保留独立终验的预留种子。52 档全部通过后，照常生成 `pd_comparison.json` 与 `study_results.json`。

如果后续在门槛处停下，可以把 `--run-dir` 指向新的已停止目录，用新的 `--out` 再次续跑。入口会按保存的检查点识别 28 维观测，同时继承确认种子。

### 第 35 档的 15 m/s 保持能力实验

用已通过第 34 档的 28 维 actor，从同一 `last_accepted.pt` 启动三组 17.5 m/s 单机航线仿真。每组训练 4 轮，每轮采集 160 回合，执行 64 次监督更新，每批最多 8,192 条标签。开发集沿用课程配置，确认集使用 `319801` 和 `319802`。两组评估各 64 回合，并使用相同场景对比名义 PD。旧档回归按原课程容差评估。

| 组 | 17.5 m/s | 15 m/s | 更早锚点 | 历史场景 | 15 m/s 标签 |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 80 | 24 | 24 | 32 | 补偿 PD |
| B | 64 | 40 | 24 | 32 | 补偿 PD |
| C | 80 | 24 | 24 | 32 | 初始冻结 actor |

在仓库根目录运行。将 `run` 指向包含 `progress.json`、`last_accepted.pt` 和 `curriculum.yaml` 的种子目录。

```bash
run=runs/cooperative_v2_seed71_context_full_pd

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_cooperative_retention.py \
  --arm C --run-dir "$run" --config "$run/curriculum.yaml" \
  --fit-device cuda --smoke --out runs/retention_175_smoke

for arm in A B C; do
  CUDA_VISIBLE_DEVICES=0 python -u scripts/run_cooperative_retention.py \
    --arm "$arm" --run-dir "$run" --config "$run/curriculum.yaml" \
    --fit-device cuda --out "runs/retention_175_${arm}" || break
done
```

正式运行需要与课程 YAML 匹配的历史检查点，路径可用 `--reference` 指定。GPU 用于监督更新，采样和评估使用 CPU。快速检查只收集少量新旧档轨迹并执行一次更新。可用 `--replicate 1` 和新输出目录重复全部三组，切换采样随机种子并继续使用相同的配对评估场景。

每组的 `training.json` 记录实际配额、标签来源及拟合耗时。`comparison.json` 的 `passes_both_gates` 同时检查两个评估集上的新档成绩和旧档回归。查看 `old_level_regressions.speed_straight_15.p95_delta_m` 比较 15 m/s 保持能力。名义 PD 的成绩和逐场景配对摘要记录在 `pd` 和 `candidate_vs_pd`。本实验只保存新目录中的候选权重 `candidate.pt`，原进度可继续使用。默认实验预算与各组设置见 [JSON 配置](configs/cooperative_ablations/04_speed175_retention.json)。

### 第 35 档的旧档教师复验

[复验配置](configs/cooperative_ablations/05_speed175_replay_teachers.json)沿用 C 的回放配额及四轮训练预算。D 在轮换采到 `line_joint` 和 `turns_joint` 时也用冻结 actor 标注，E 仅在 15 m/s 以 75% 冻结 actor 和 25% 补偿 PD 线性混合动作标签，F 仅把 C 的拟合学习率减半。复验确认种子是 `319901` 和 `319902`。

```bash
run=runs/cooperative_v2_seed71_context_full_pd
experiment=configs/cooperative_ablations/05_speed175_replay_teachers.json

for arm in C D E F; do
  CUDA_VISIBLE_DEVICES=0 python -u scripts/run_cooperative_retention.py \
    --experiment "$experiment" --arm "$arm" --replicate 1 \
    --run-dir "$run" --config "$run/curriculum.yaml" --fit-device cuda \
    --train-only --out "runs/retention_replay_${arm}" || break
done
```

每轮权重保存为 `candidate_round_01.pt` 至 `candidate_round_04.pt`。先用 `--evaluate screen` 检查开发集的 17.5 m/s 和 15 m/s，通过后再用 `--evaluate development` 检查全套旧档及 PD 对照。选定权重后，对同一个文件运行 `--evaluate confirmation`。每次评估使用新输出路径，评估文件记录候选权重的 SHA-256。以下命令以 D 的第 4 轮为例。

```bash
python -u scripts/run_cooperative_retention.py \
  --experiment "$experiment" --arm D --replicate 1 \
  --run-dir "$run" --config "$run/curriculum.yaml" \
  --candidate runs/retention_replay_D/candidate_round_04.pt \
  --evaluate development --out runs/retention_replay_D_round4_dev
```

### 单机航线的跨速度对照

[跨速度实验配置](configs/cooperative_ablations/06_cross_speed_transfer.json)定义四组对照和共同的评估场景。窄带组的巡航速度为 17.5 m/s，联合组采样 15.5–19.5 和 21.5–24.5 m/s。速度变化模板最多偏离巡航值 0.5 m/s，20–21 m/s 的内部区间保留给插值测试。两组分别训练全动作模型和以名义 PD 为底座的残差模型。两类模型使用同一动作缩放及相同的演示、PPO 采样和小批次预算。全动作模型从 28 维候选的 actor 权重出发，残差模型的初始确定性输出等于名义 PD。根据训练日志分别设置两类模型的探索尺度和 PPO 学习率，实际更新数和 KL 值记录在 `training.json`。

从仓库根目录运行。将 `source` 指向你的 28 维 E 候选权重。训练默认使用 CPU，可追加 `--fit-device cuda` 在 GPU 上执行监督拟合和 PPO 优化。动力学采样与评估在 CPU 上运行。每个输出目录自动保存监督拟合结束的 `bc.pt` 和 PPO 结束的 `candidate.pt`。

```bash
source=runs/speed175_E_seed71_candidate.pt
mkdir -p runs/speed_transfer

for seed in 71 171 271; do
  for arm in narrow_full joint_full narrow_residual joint_residual; do
    python -u scripts/run_cooperative_speed_transfer.py --source "$source" \
      train --arm "$arm" --seed "$seed" \
      --out "runs/speed_transfer/${arm}_${seed}" || exit 1
  done
done

python -u scripts/run_cooperative_speed_transfer.py --source "$source" \
  evaluate --checkpoints runs/speed_transfer/*/candidate.pt \
  --out runs/speed_transfer/results
```

评估包含名义 PD、20.5 m/s 插值、27.5 m/s 外推，以及未参与训练的双弯和风延迟组合。用 `--case interpolation_205` 等参数单独跑一组场景，可对不同场景使用独立输出目录并行评估。把 `bc.pt` 也传入 `--checkpoints` 可查看 PPO 前后的差异。逐回合成功、航迹误差、速度指令饱和与底层指令饱和写入 `comparison.json`。

迁移旧 actor 时可使用 `narrow_full_adapted` 和 `joint_full_adapted`。适配层按原课程的速度与动作缩放表插值，保留旧模型对观测与物理速度指令的解释，再转换到统一仿真接口。窄带和联合组的其余训练预算相同。

```bash
for seed in 71 171 271; do
  for arm in narrow_full_adapted joint_full_adapted; do
    python -u scripts/run_cooperative_speed_transfer.py --source "$source" \
      train --arm "$arm" --seed "$seed" \
      --out "runs/speed_transfer/${arm}_${seed}" || exit 1
  done
done

python -u scripts/run_cooperative_speed_transfer.py --source "$source" \
  evaluate --eval-seeds 323101 323102 \
  --checkpoints runs/speed_transfer/*_full_adapted_*/candidate.pt \
    runs/speed_transfer/joint_residual_*/candidate.pt \
  --out runs/speed_transfer/adapted_results
```

#### 在 SSH 服务器上运行完整跨速度实验

用服务器上安装了 CUDA 版 PyTorch 的 Python 环境。先用一组快速检查验证 CUDA 可以完成监督拟合和 PPO，再训练 6 组控制器 × 3 个种子。

```bash
source=runs/speed175_E_seed71_candidate.pt
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_cooperative_speed_transfer.py \
  --source "$source" train --arm joint_residual --seed 71 \
  --fit-device cuda --smoke --out runs/speed_cuda_smoke

CUDA_VISIBLE_DEVICES=0 bash scripts/run_cooperative_speed_suite.sh \
  train "$source" runs/speed_cuda_checkpoints cuda
bash scripts/run_cooperative_speed_suite.sh \
  evaluate "$source" runs/speed_cuda_checkpoints runs/speed_cuda_evaluation 4
```

对已有权重直接运行 `evaluate`，传入含 18 个实验子目录的权重目录。每个子目录包含 `bc.pt` 和 `candidate.pt`。最后一个参数是并行的 CPU 评估进程数。评估同时覆盖两套配对场景、指定场景的 PPO 前后对比、冻结 E 的动作缩放复测，以及两种转弯负荷。结果和日志分别保存在 `common/`、`adapted/`、`audit/` 和 `logs/`。训练日志包含采样和拟合耗时，CUDA 运行还会记录 PyTorch 张量的显存峰值。

#### 与主实验并行的补充实验

[补充实验配置](configs/cooperative_ablations/07_cross_speed_parallel.json)使用独立的场景种子。主训练运行期间可从一个独立的 Git worktree 启动补充实验。

- `wind-delay` 在 20.5 和 24 m/s 各跑静风零延迟、仅风、仅 40 ms 延迟、风加 40 ms 延迟。四种条件共享路线、初始扰动和测评样本。汇总记录单因素差值和交互项。
- `endurance` 跑 60 秒预定航线，包括 20.5 m/s 直线、24 m/s 变速、带风和延迟的组合以及 27.5 m/s 静风直线。前后各取 10 秒的航迹 P95 对比漂移，末窗完整的回合数单独记录。
- `all` 运行前两项共 13 个 CPU 评估任务。比较名义 PD、读取仿真扰动的补偿 PD、联合全动作和联合 PD 残差。
- `disturbed` 按原预算补训一组包含风与延迟的联合残差，默认 3 个种子且在 CPU 拟合。用同设备训练的原联合残差作对照，检查风与延迟的交叉测试和 17.5 m/s 保持。可用已归档的 CPU 权重，或以 `--fit-device cuda` 配对服务器训练的 CUDA 权重。

```bash
run_root="$HOME/PPO_RL/runs"
bundle="$run_root/cross_speed_transfer_checkpoints"
initial="$bundle/source/speed175_E_seed71_candidate.pt"

# 立即用归档权重复评。主 GPU job 可在另一个 tmux 会话继续。
nice -n 10 python -u scripts/run_cooperative_speed_extras.py \
  --route all --source "$initial" --checkpoints "$bundle/checkpoints" \
  --workers 2 --out "$run_root/speed_extra_archive"

# 最多等待 12 小时。主实验所需的候选文件齐全后自动开始 CPU 诊断。
nice -n 10 python -u scripts/run_cooperative_speed_extras.py \
  --route wind-delay --source "$initial" --checkpoints "$run_root/speed_cuda_checkpoints" \
  --wait-minutes 720 --workers 1 --out "$run_root/speed_extra_cuda"

# 补训抗扰残差，与归档的同预算 CPU 联合残差比较。
nice -n 10 python -u scripts/run_cooperative_speed_extras.py \
  --route disturbed --source "$initial" --checkpoints "$bundle/checkpoints" \
  --fit-device cpu --workers 1 --out "$run_root/speed_extra_disturbed"
```

在新会话中任选需要的命令，输出路径需为新目录。每个场景保存 `comparison.json`，完成后生成 `summary.json`，日志位于 `logs/`。使用 `--case` 或 `--seeds 71` 可以缩小运行规模。现场资源紧张时可把 `--workers` 设为 `1`。

#### 时变延迟与时间对齐实验

[时间对齐配置](configs/cooperative_ablations/08_delay_alignment.json)定义四种控制器和九个配对场景。原 PD 使用原延迟读数，对齐 PD 用报出的传感器时龄和延迟速度把位置外推到当前时刻。两组残差使用相同的 29 维输入、训练条件和预算，仅改变 PD 底座。两组训练都使用对齐后的补偿 PD 生成监督标签。仿真真值用于生成补偿标签，评估策略获取传感器读数与报出的时龄。

训练延迟覆盖 0–60 ms。评估包括 17.5 m/s 零延迟保持、20.5 m/s 固定 40 ms 和逐回合变化、途中随机改变延迟、同场景的 ±20 ms 时间戳偏差、24 m/s 未见双弯与 60 秒长航线，以及 27.5 m/s 压力测试。测评延迟可达 80 ms。传感器时间戳按因果顺序前进，接收侧保留最新的一帧。偏差场景复用对应的航线、风、延迟过程和初始条件，通过单独改变报出的时龄来检验敏感性。

从仓库根目录运行。先评估两种 PD，再各训练 3 个种子的残差。监督拟合和 PPO 可用 CUDA，轨迹采样和评估使用 CPU。

```bash
initial=runs/cross_speed_transfer_checkpoints/source/speed175_E_seed71_candidate.pt
out=runs/delay_alignment
entry=scripts/run_cooperative_delay_alignment.py

python -u "$entry" --source "$initial" evaluate --out "$out/pd_development"

for seed in 71 171 271; do
  for arm in raw_residual aligned_residual; do
    CUDA_VISIBLE_DEVICES=0 python -u "$entry" --source "$initial" \
      train --arm "$arm" --seed "$seed" --fit-device cuda \
      --out "$out/weights/${arm}_${seed}" || exit 1
  done
done

python -u "$entry" --source "$initial" evaluate \
  --checkpoints "$out"/weights/*/candidate.pt --out "$out/development"
```

可用 `--case jitter_24_turns` 等参数单独执行场景。将 `bc.pt` 一并传给 `--checkpoints` 能测量 PPO 的增量。开发集选定候选后，用 `--split confirmation` 和新输出路径复验同一份权重。建议首先在途中时变的三类场景中比较 `paired_vs_aligned_pd`，同时确认 17.5 m/s 保持和越界指标。

#### 时间戳校准和短时运动预测

[校准实验配置](configs/cooperative_ablations/09_timestamp_calibration.json)复用预定单机航线和时变传感器延迟，比较原始时间对齐、起飞前单次校准、每 2 秒校准、周期校准加有界加速度预测，以及用真实时龄的仿真参照。校准使用模拟的独立双向对时探测，每批取往返时延最短的三次测量的偏差中位数，探测返回后才更新估计。偏差估计依据四时间戳公式。 [RFC 5905](https://datatracker.ietf.org/doc/html/rfc5905)

评估包含固定 ±20 ms 时钟偏差、60 秒内从 −20 到 +30 ms 的人为漂移、上行额外 24 ms 的不对称探测链路，以及 27.5 m/s 压力测试。每个设置用两组独立种子各评估 32 回合。校准和评估在 CPU 上运行。运动预测只在收到更新的传感器样本后从速度差估计加速度。

```bash
initial=runs/cross_speed_transfer_checkpoints/source/speed175_E_seed71_candidate.pt
entry=scripts/run_cooperative_timestamp_calibration.py

python -u "$entry" --source "$initial" \
  --split development --out runs/timestamp_09_development
python -u "$entry" --source "$initial" \
  --split confirmation --out runs/timestamp_09_confirmation
```

可用 `--case clock_drift_24` 等参数单独运行场景。在 `comparison.json` 中查看时钟偏差估计误差、各方法的 P95 和成功回合，以及加速度版相对周期校准版的配对结果。真实时龄参照单独标为 `oracle_pd`。

#### 对时链路切换、中断和拥塞

[链路可靠性配置](configs/cooperative_ablations/10_clock_reliability.json)在同一航线和初始条件下模拟七类场景。比较每 2 秒更新的单链路基线、RTT 硬门控、门控加时钟漂移外推、用偏差预测一致性保留高 RTT 样本、双链路选择，以及独立的真实时龄仿真参照。估计器仅接收已经返回的探测包及其四时间戳。链路故障标记和模拟真值不用于选择正常控制器的动作。

RTT 门控以起飞前探测的 RTT 加配置余量为阈值。漂移外推只拟合历史接受的偏差，且设有斜率和时长上限。双链路实验测试独立备用路径，也包括主备同时存在方向性偏差的负对照。

```bash
initial=runs/cross_speed_transfer_checkpoints/source/speed175_E_seed71_candidate.pt
entry=scripts/run_cooperative_clock_reliability.py

python -u "$entry" --source "$initial" --split development --out runs/clock_10_dev
python -u "$entry" --source "$initial" --split confirmation --out runs/clock_10_confirm

# 扩展复验使用第三组独立种子，每个场景、每种控制器 128 回合。
python -u "$entry" --source "$initial" --split extended --out runs/clock_10_extended
```

批量实验的主要开销在 CPU 轨迹仿真。用 `--case switch_24` 等参数把不同场景分给不同 CPU 进程，各自指定新的输出目录。汇总记录成功数、航迹 P95、偏差估计 P95、探测拒绝和备用链路选择次数。

#### 高速航线复跑与 52 关泛化评估

[第 11 轮复跑配置](configs/cooperative_ablations/11_tracking_replay.json)使用第 10 轮的 `launch.json` 和 `comparison.json`，按原始种子和槽位复跑 27.5 m/s 场景，并对共同失败回合保存逐时刻误差。用 [扰动观测器配置](configs/cooperative_ablations/11_tracking_replay_observer.json) 或 [启动阶段配置](configs/cooperative_ablations/11_tracking_replay_startup.json) 可以对照相应方案。

[第 12 轮评估配置](configs/cooperative_ablations/12_full_course_controller_eval.json)在 V2 原课程 52 关比较 7 种固定控制器。扩展组每关每种方法有 256 个配对回合。`standard` 和 `pilot` 分别运行 128 和 32 个回合，可以在同一输出目录复用已完成分片。原生课程使用无偏模拟时间戳，对时链路故障由第 10 轮单独测试。

从仓库根目录运行，将 `initial` 指向已有的 28 维候选权重。

```bash
initial=runs/cross_speed_transfer_checkpoints/source/speed175_E_seed71_candidate.pt
fixed=runs/course12_fixed
entry=scripts/run_cooperative_full_course_residual.py

bash scripts/run_cooperative_course12_parallel.sh fixed 8 \
  --source "$initial" --split extended --out "$fixed"

CUDA_VISIBLE_DEVICES=0 python -u "$entry" train \
  --source "$initial" --arm observer_residual --seed 71 --fit-device cuda \
  --out runs/course12_observer_residual_71

bash scripts/run_cooperative_course12_parallel.sh learned 8 \
  --source "$initial" --split extended --fixed-dir "$fixed" \
  --checkpoint runs/course12_observer_residual_71/candidate.pt \
  --out runs/course12_observer_residual_71_eval
```

[残差训练配置](configs/cooperative_ablations/12_full_course_residual.json)支持 `aligned_residual`、`integral_residual` 和 `observer_residual`，训练种子为 71、171、271。每组训练只从 18 关采样。评估冻结权重后，`summary_extended.json` 分别汇总训练关和 34 个整关留出场景。CUDA 执行行为克隆和 PPO 更新，轨迹采样及评估使用 CPU。分片命令中的 `8` 为 CPU 进程数。每个训练方案及种子的检查点和评估请分别使用独立的输出目录。固定控制器和残差评估应使用相同的 PyTorch 环境。

#### 30 m/s 航线的仿真限幅消融

[第 13 轮配置](configs/cooperative_ablations/13_sim_envelope_ablation.json)用同一扰动观测器比较四个仿真控制配置。覆盖 30 m/s 的 20 秒直线关和 90 秒长航关，另用 27.5 m/s 直线关检查低速回归。

| 配置 | 30 m/s 关水平速度指令尺度 | 倾角上限 |
| --- | ---: | ---: |
| `baseline` | 38 m/s | 35° |
| `command_scale_42` | 42 m/s | 35° |
| `tilt_38` | 38 m/s | 38° |
| `tilt_40` | 38 m/s | 40° |

基线和两组仅调倾角的配置沿用各关原生速度尺度，所以 27.5 m/s 关原生尺度仍为 35 m/s。速度尺度用于换算速度指令。原任务评分、随机动力学、加速度上限和推力配置沿用第 12 轮。

```bash
initial=runs/cross_speed_transfer_checkpoints/source/speed175_E_seed71_candidate.pt
out=runs/course13_sim_envelope

bash scripts/run_cooperative_course12_parallel.sh envelope 8 \
  --source "$initial" --out "$out" --split replay

bash scripts/run_cooperative_course12_parallel.sh envelope 8 \
  --source "$initial" --out "$out" --split confirmation
```

`replay` 使用第 12 轮原来的 8 个种子，`confirmation` 使用另外 8 个。每组每关每方案 256 回合，共 3,072 次 CPU 仿真。也可以追加 `--case speed_straight_30` 或 `--seed 329202` 做小规模试跑，并为试跑指定单独的 `--out`。同一份正式结果可以在再次运行时续跑，对应汇总文件为 `summary_replay.json` 和 `summary_confirmation.json`。

先看原课程通过门槛、配对成功与失败、越界和安全停止。再对照最差一成回合的航迹 P95、末 5 秒沿航线平均速度、终点落后量、倾角贴近上限的比例，以及水平速度指令饱和比例。两组中均优先考虑能改善 30 m/s 尾部误差且在 27.5 m/s 对照关维持表现的较小调整。

#### 40° 仿真课程的从零训练与恢复

[40° 课程 YAML](configs/cooperative_flight_curriculum_v2_3km_30mps_tilt40.yaml)保留 V2 原 52 关、评分和晋级门槛。训练、开发检查和终验采用统一的 40° 控制器倾角限幅。学生从随机权重开始，使用 28 维观测（含动作尺度特征）、教师示范和学生轨迹重标。历史 `retained_policy.pt` 提供模型结构和冻结对照，运行器按配置核对其校验值。CUDA 执行监督拟合，仿真与评估在 CPU 上运行。

从仓库根目录运行。历史权重位于其他位置时，修改 `ref`。

```bash
entry=scripts/run_cooperative_v2_tilt40.py
ref=runs/route_delay_robustness_20261130/full/retained_policy.pt
out=runs/course14_tilt40_seed71

CUDA_VISIBLE_DEVICES=0 python -u "$entry" --smoke --fit-device cuda \
  --fit-updates-per-round 2 --reference "$ref" --out "${out}_smoke"

CUDA_VISIBLE_DEVICES=0 python -u "$entry" --from-scratch --fit-device cuda \
  --reference "$ref" --seeds 71 --out "$out"
```

进程中断后，使用原配置、设备、训练预算和输出目录运行 `--resume`。每个种子从最后通过的关卡边界恢复，正在训练的关卡从头重跑。

```bash
CUDA_VISIBLE_DEVICES=0 python -u "$entry" --resume --fit-device cuda \
  --reference "$ref" --out "$out"
```

`seed_71/progress.json` 记录关卡与晋级状态，`seed_71/last_accepted.pt` 保存最近的晋级权重。若某关耗尽预算，状态为 `stopped_at_gate`。通过 52 关后自动运行独立终验，结果保存在 `seed_71/study_results.json`。

#### 59 关随机航线与轨迹回放

[59 关 YAML](configs/cooperative_flight_curriculum_v2_3km_30mps_tilt40_randomized59.yaml)保留原课程，追加两道按种子生成的仿真长航线。要从随机权重开始训练，在第 14 轮训练命令中追加 `--config configs/cooperative_flight_curriculum_v2_3km_30mps_tilt40_randomized59.yaml`，并使用新的输出目录。

轨迹评估使用已有检查点和该次运行保存的 `curriculum.yaml`。默认优先选终验通过的权重，否则使用最近晋级权重，只评估检查点已通过的关卡。按原课程独立评估种子重放，每关按种子和槽位顺序选出前两个成功回合。若成功回合不足，汇总会记录实际选到的数量。

```bash
python -m pip install -e '.[trajectories]'

run=runs/course16_tilt40_randomized59/seed_71
out=runs/course16_trajectory_report_seed71
python -u scripts/render_cooperative_v2_trajectories.py run \
  --run-dir "$run" --out "$out" --examples-per-level 2
```

每关目录中包含 3D GIF、速度和过载 PNG，以及按仿真策略步记录的 CSV。GIF 带时标并压缩播放长度。速度曲线比较受控无人机和自身预定参考的水平速度，CSV 同时记录三维速度。过载为每个策略步平均比力的模，计算为速度差分得到的加速度减去 NED 重力向量，再取模并除以重力加速度。首个采样点无前一步，因此过载记为缺失。

`course_sequence.png` 按关卡顺序拼接每关首个成功回合的速度与过载曲线。图中每个区段来自独立回合。`summary.json` 记录已评估的关卡、回放选择和输出位置。回放会在选够样本后停止增加种子，因此回放汇总中的成功数以实际运行批次为分母。

可用 `--level speed_endurance_30` 等参数做单关回放，`--gif-frames 0` 仅生成 CSV 和图表。全课程可将相同命令分配到多个 CPU 进程，各加一个不同的 `--shard k/n`。分片完成后把命令的 `run` 换成 `summarize`，沿用同一组输入参数和输出目录生成汇总。已完成的关卡可以复用，同一次分片运行请使用一致的样本、配置和检查点。训练结束前也可用 `--controller pd --config <课程 YAML> --reference <历史 retained_policy.pt>` 预览仿真回放，另用新的输出目录。

##### 旧关 P95 警告模式与存档续训

续训沿用该运行保存的课程 YAML、预算和训练设备。第 14 轮的 52 关存档可以使用本分支续跑原流程，回放工具也能读取相同的存档。以下命令从原运行的 `last_accepted.pt` 恢复。

```bash
out=runs/course14_tilt40_seed71
ref=runs/route_delay_robustness_20261130/full/retained_policy.pt

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_cooperative_v2_tilt40.py \
  --resume --warn-old-course-p95 --fit-device cuda \
  --reference "$ref" --config "$out/curriculum.yaml" --out "$out"
```

`--warn-old-course-p95` 将仅有航迹 P95 超限的旧关记录为 `RETENTION_WARNING`，并允许合格的当前关继续累计晋级检查。当前关门槛、旧关成功率容差和安全要求照常执行。警告写入训练日志及 `seed_71/progress.json`。最终认证时，程序用原开发种子重新检查包含警告的旧关，并在 `study_results.json` 中记录仍未恢复的项目。

用原存档出图时，将回放工具的 `--run-dir` 指向 `"$out/seed_71"`。回放会选用该种子已保存的终验权重或最近晋级权重。对不同检查点分别使用独立的回放输出目录。


### 任务条件化 DAgger＋PPO（Course 19）

新增独立训练入口，区分 PD 教师、特权教师、轨迹 PD 与目标 PD 评估基线。跟随、首次交会和持续跟踪使用独立的逐步奖励，共享条件化策略。原 59 关配置与追加 6 个动态交会的 65 关配置，以及纯 DAgger、DAgger＋PPO、特权教师消融均已提供。完整命令、奖励定义、信息边界及检查点兼容说明见 [任务条件化课程文档](docs/task_conditioned_curriculum.md)。

```bash
python scripts/run_task_conditioned_curriculum.py smoke --device cuda --out runs/course19_smoke
python -u scripts/run_task_conditioned_curriculum.py train --experiment configs/task_conditioned/19_dagger_ppo_65.yaml --seed 71 --device cuda --out runs/course19_65/seed_71
```
