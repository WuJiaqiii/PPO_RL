# Batch30：高速固定翼制导、相机与 FOV 消融

Branch：`experiment/b30-fixedwing-guidance-ablations`  
基线：Batch29 `experiment/b29-fixedwing-capture`

Batch30 不改变 Batch28/Batch29 的正式任务定义；它把“终端 FOV / 可见性”和“制导律”拆成可独立开关的消融变量，并提供一个统一的实验启动器。

## 1. 这一版实际实现了什么

### 1.1 相机模式

Batch29 的相机实际上是 **世界 +X 稳定相机**（`camera.mode=world`，沿用 Batch2x 的简化）。之前很多 `visibility` 失败是“目标离开世界 +X 视锥”或近距目标不在视锥内，而这并不完全等同于“固定翼机头指着目标”。Batch30 新增：

| 模式 | 实现 | 用途 |
|---|---|---|
| `world` | 保留 Batch29 世界稳定 +X 相机 | 复现 B29 基线 |
| `body` | 相机沿机体 X 轴，图像误差转换回世界坐标 | 机头固定相机消融 |
| `gimbal` | 理想两轴目标跟踪云台，有限 pan/tilt 角 | 解耦机体姿态与目标指向的消融 |

`gimbal` 是理想目标跟踪模型：在 pan/tilt 限制内相机指向目标，目标在图像中心；它没有舵机动态、跟踪延迟、遮挡、检测损失。它用于回答“如果观测几何不是瓶颈，最多能到多少”，不是实机云台模型。

新增配置字段：

```yaml
world:
  camera:
    mode: world              # world | body | gimbal
    gimbal_pan_deg: 75
    gimbal_tilt_deg: 55
```

### 1.2 Shadow 几何诊断

`diagnostics.shadow: true` 是**诊断模式**：

- 不把 `visibility` 当作终止条件；
- 当目标不可见时用真值目标状态继续给控制器，用于估计“纯几何进入”的上界；
- 正式判分仍以正常模式为准；
- 不应把 shadow 结果当作真实视觉系统性能，它仅回答“几何上是否本来能进 1 m 球”。

新增行字段：`fov_margin_min`、`visible_fraction`、`shadow`。

### 1.3 固定翼制导模式

`capture.guidance`：

- `pd`：Batch29 的基线位置/速度闭环；
- `pp`：纯追踪；
- `pn`：PN 侧向修正 + 基线速度/垂直回路；
- `apn`：APN 目标加速度前馈；
- `apn_terminal`：远距 APN，近距切到 LOS/相对速度终端模式（简化的 terminal capture-angle，不是完整 BPNG）。

实现上：

- PN/APN 的状态量为相对位置、相对速度、close speed、LOS 角速率；
- APN 使用目标加速度估计；
- PN/APN 叠加在原有速度/位置回路上，否则当目标与追踪机速度平行但存在初始横向/纵向偏移时，纯 PN 会给出零法向加速度，无法修正初始几何；
- `apn_terminal` 在 `terminal_range_m` 内把相对速度沿 LOS 方向对齐，并限制 closing，以减少终端侧向/纵向相对速度；
- 垂直通道保留 Batch29 的 `gamma_des` 逻辑；本轮 smoke 测试发现把 PN 垂直分量直接映射到俯仰会显著破坏高度保持，因此垂直 PN 留待下一步单独验证。

可用参数（默认值）：

```yaml
capture:
  guidance: pd
  pn_gain: 1.0
  apn_target_gain: 0.5
  terminal_range_m: 15.0
  terminal_time_s: 1.0
  terminal_min_closing_mps: 1.0
  terminal_max_closing_mps: 25.0
  terminal_gain: 1.0
  reward:
    fov_weight: 0.0
```

`fov_weight > 0` 会在每一步对 `0.5 - fov_margin` 施加惩罚，用于 E3 的 FOV 感知奖励消融。

### 1.4 消融启动器

新增 `batch30.py`：

- 默认配置 `configs/capture_fixedwing.yaml`；
- 默认 AirLib 后端；
- 支持 `--variant`、`--seeds`、`--seed`、`--train-seed`、`--out`；
- 每个 variant 写入 `runs/b30/<variant>/<mode>/`；
- `batch30_lite.zip` 包含 manifest、summary、episodes；
- 新增 `--list-variants`。

Variants：

```text
e0_fixed       e0_shadow
e1_pd          e1_pp          e1_pn
e1_apn         e1_terminal
e2_world       e2_body        e2_gimbal
e2_gimbal_pd   e2_gimbal_apn  e2_gimbal_pn
e3_ppo         e3_ppo_pd
```

> 正式 5 测试种子 / 3 训练种子结果见 [BATCH30_RESULTS.md](BATCH30_RESULTS.md)。本节保留最初 2 种子 smoke 结果，便于对照。

## 2. 第一轮验证结果

以下是 B30 初版的 smoke/首轮结果（2 个测试种子、30 个唯一回合；不是最终统计结论）。全部变量为：

- 目标 100 m/s，追踪机初始 100 m/s，速度上限 125 m/s；
- 1 m 球首次进入、0.25 px 抖动、10 km 场地；
- 固定翼 AirLib 简化模型，T/W=2.0；
- 固定控制器，不含 PPO，除非特别说明。

### 2.1 制导消融（world 相机，30 回合）

| guidance | 捕获 | 均值最小距离 | 中位捕获时间 | 失败 |
|---|---:|---:|---:|---|
| pd | 8/30 | 5.50 m | 7.32 s | visibility 22 |
| pp | 8/30 | 11.83 m | 13.62 s | visibility 22 |
| pn | 7/30 | — | — | visibility |
| apn | 8/30 | — | — | visibility |
| apn_terminal | 6/30 | — | — | visibility |

结论：在本轮 30 回合、world 相机下，PN/APN/terminal 没有优于 PD；PP 虽然同为 8/30，但最小距离和捕获时间明显更差。PN/APN 在当前固定翼约束、目标轨迹族和初始化下没有显示出稳定的终端收益。

### 2.2 相机/FOV 消融

| 相机 | PD | PN | APN | APN-terminal |
|---|---:|---:|---:|---:|
| world | 8/30 | 7/30 | 8/30 | 6/30 |
| body | — | — | — | 7/30 |
| gimbal | 17/30 | 17/30 | 17/30 | 18/30 |

**gimbal 从 world 的 8/30 提升到 17–18/30**，是本轮最显著的单因素变化。世界/机头相机在 30 回合下接近；body 的 APN-terminal 为 7/30，仍明显低于 gimbal。

### 2.3 Shadow 几何上界

固定 PD 控制器，30 回合：

| 相机 | 正常可见捕获 | shadow 几何进入 |
|---|---:|---:|
| world | 8/30 | 18/30 |
| body | 8/30 | 18/30 |
| gimbal | 17/30 | 21/30 |

- shadow 的 18/30 是“用真值目标继续飞”的几何上界，不是视觉系统成绩；
- world/body 可见捕获 8/30，而 shadow 几何进入 18/30，说明相当一部分失败确实由可见性/视锥约束造成；
- gimbal 把可见捕获推近几何上界（17 vs 21），但仍有 4 个回合的差距，来自几何、云台限制、终端和初始条件等；
- 这支持“下一阶段优先修 FOV/观测几何，而不是先拉长 PPO”。

### 2.4 目标族（gimbal + APN-terminal）

| 目标族 | 捕获 |
|---|---:|
| retain | 6/6 |
| surge | 4/6 |
| turns | 3/6 |
| climb | 5/6 |
| mixed | 0/6 |

`mixed` 仍是明确瓶颈；`turns` 和 `surge` 仍有提升空间。`retain` 已经饱和。

### 2.5 E3：残差 PPO smoke

`e3_ppo`：gimbal + APN-terminal + `fov_weight=0.2`，训练 8 次 PPO 更新，1 个训练种子：

| 模型 | 捕获 |
|---|---:|
| fixed | 18/30 |
| best | 18/30 |
| last | 18/30 |

验证选模选到第 0 次更新；8 次训练没有带来提升。这不能说明 RL 上限，只能说明当前 8 次更新和当前奖励下没有增量。正式 E3 需要多个训练种子和更长训练，且应在 E1/E2 胜出配置上做。

## 3. 消融实验设计

### 3.1 主矩阵

| ID | 变量 | 控制 | 目的 |
|---|---|---|---|
| E0 | 正常/可见性判分 vs shadow | 同一 fixed 控制器 | 量化纯几何上界与视觉约束差距 |
| E1 | guidance：pd/pp/pn/apn/apn_terminal | 相机 world、fixed | 单独比较制导律 |
| E2 | camera：world/body/gimbal | 相同 guidance、fixed | 单独比较观测几何 |
| E2b | gimbal 下 guidance | 相机 gimbal | 检查制导与 FOV 的交互 |
| E3 | PPO best analytic vs no PPO | gimbal + best guidance | 检查残差 RL 增量 |
| E3b | FOV reward 开/关 | 同动作/相机 | 检查 FOV 奖励项 |
| E4 | 高保真/控制面 | 后续 | sim-to-real |

### 3.2 统计协议

当前只有 2 个测试种子、30 回合；不建议据此做显著性结论。正式消融建议：

- 测试种子 5–10 个；每个 variant 5 个种子时 75 回合，10 个种子时 150 回合；
- 每族至少 30 回合；当前每族只有 6 回合；
- 至少 3 个训练种子（E3）；
- 训练/验证/测试种子严格分离；
- 报告 95% CI（Wilson/Clopper–Pearson 或 bootstrap）、配对差值、best/last；
- 不以单次 best 或单一种子作为结论；
- 固定同一初始化集合和同一测试种子，保证配对可比。

### 3.3 关键对照

- E0：`e0_fixed` vs `e0_shadow`（只切换 shadow）；
- E1：`e1_pd` 作为控制，其他只切换 `capture.guidance`；
- E2：`e2_world`、`e2_body`、`e2_gimbal` 只切换 camera；
- E3：`e3_ppo` 与对应的 `capture` 基线（同 camera/guidance），以及 `e3_ppo_pd`；
- 每次只改一个主要因素，避免把“相机 + 制导 + RL”混在一起解释。

## 4. 启动指令

远程：

```bash
cd /media/kaneki/5490675f-8f6a-4932-bae3-f457edde3ca0/wujiaqi/UAV_RF/code-dsh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate airsim
git pull --ff-only
```

选择测试种子：

```bash
SEEDS="429101 429102 429103 429104 429105"
OUT="runs/b30_ablation"
```

### E0：诊断

```bash
for v in e0_fixed e0_shadow; do
  python -u batch30.py full --variant "$v" --out "$OUT" --seeds $SEEDS
done
```

### E1：制导消融

```bash
for v in e1_pd e1_pp e1_pn e1_apn e1_terminal; do
  python -u batch30.py full --variant "$v" --out "$OUT" --seeds $SEEDS
done
```

### E2：相机/FOV 消融

```bash
for v in e2_world e2_body e2_gimbal; do
  python -u batch30.py full --variant "$v" --out "$OUT" --seeds $SEEDS
done
```

进一步检查 gimbal 下 guidance 交互：

```bash
for v in e2_gimbal_pd e2_gimbal_apn e2_gimbal_pn; do
  python -u batch30.py full --variant "$v" --out "$OUT" --seeds $SEEDS
done
```

### E3：残差 PPO

当前 base config 的 `fit` 只有 8 次更新；正式训练前先复制 `configs/capture_fixedwing.yaml` 调整 `long_range.fit` 的 rounds/chunks。

每个训练种子必须使用不同的 `--out`，否则 `manifest.json` 锁会阻止第二个训练种子写同一目录。

```bash
for seed in 3001 3002 3003; do
  python -u batch30.py all \
    --variant e3_ppo \
    --train-seed "$seed" \
    --out "runs/b30_ablation_e3_s${seed}" \
    --seeds $SEEDS
done
```

对照（相同 gimbal，PD 基线）：

```bash
for seed in 3001 3002 3003; do
  python -u batch30.py all \
    --variant e3_ppo_pd \
    --train-seed "$seed" \
    --out "runs/b30_ablation_e3_s${seed}" \
    --seeds $SEEDS
done
```

E3 正式训练前，请把 `configs/capture_fixedwing.yaml` 的 `long_range.fit` 从 8 次更新提高到所需规模；或者复制配置文件并通过 `--config` 指定。

查看变体：

```bash
python batch30.py --list-variants
```

输出位置：

```text
runs/b30_ablation/e1_pd/full/summary.csv
runs/b30_ablation/e1_pd/full/episodes_429101.csv
runs/b30_ablation/e1_pd/full/batch30_lite.zip
runs/b30_ablation/e3_ppo/all/summary.csv
```

## 5. 指标

`summary.csv` 除了 `captured`、`median_capture_s`、`mean_min_distance`、`peak_speed`、`peak_tilt`，现在增加：

- `mean_fov_margin_min`：目标在 FOV 内的最小归一化边距；
- `mean_visible_fraction`：每回合目标可见时间比例；
- `shadow`：该结果是否为 shadow 诊断。

episode 行还含：

- `fov_margin_min`、`visible_fraction`；
- `shadow`；
- 原有的 `failure`、`min_distance`、`capture_s`、`failure_code`、`over_s`。

注意：shadow 的 `fov_margin_min` 可以在目标不可见时为负值，均值没有物理意义；shadow 主要看几何捕获。正常模式才是正式成绩。

## 6. 尚未实现/限制

- 目前 gimbal 是理想目标跟踪，不是带舵机动态/延迟/遮挡的云台；下一步应加入指向角速度、延迟、视场外目标和检测丢失。
- 没有真实 YOLO/UKF 视觉链路；当前仍是合成目标状态/图像投影。
- 没有 CBF/NMPC 的硬 FOV 约束；当前是相机模式、shadow、FOV 奖励和终端速度对齐。
- PN/APN 只在侧向通道叠加；垂直 PN/完整 3D 制导和完整 BPNG 尚未实现。
- 没有控制面/失速/推进动态/真实执行器；当前是简化固定翼模型。
- 没有分层 RL/安全 shield；当前只是 baseline + 残差 PPO。
- `e3_ppo` 只有 8 次更新且只用一个训练种子；不能据此判断 RL 上限。
- 当前 30 回合结果不是最终统计结论，应跑 5–10 个测试种子。

## 7. 建议的下一步顺序

1. 先跑 E0，确认 shadow 与可见捕获的差距；
2. 跑 E1，确定 PD/PN/APN/terminal 的最低失败基线；
3. 跑 E2，验证 gimbal 是否是主要收益来源；
4. 在 E1/E2 胜出配置上做 E3 的多训练种子、多测试种子；
5. 若 E2 的 gimbal 收益成立，再决定是推进理想云台动态，还是实现固定相机的 CBF/sector FOV 约束；
6. 最后再做高保真固定翼和实机。

当前首轮结果已经明确：**gimbal / 观测几何是本轮最有效的单因素；PN/APN 和 8 次 PPO 都没有显示出稳定增量。** `mixed` 仍是最难目标族，需要单独做制导/轨迹分析。
