# Batch38：传统纯比例导引、PPO 对比与追踪机初速测试

版本：38.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（统一分支，未新建）

## 1. 纯比例导引实现

新增 `guidance: ppn`。与 B37 的 augmented PN 的区别：

| 项 | augmented PN (`pn`, B37) | pure PN (`ppn`, B38) |
|---|---|---|
| PN 加速度 | `N*Vc*(omega x rhat)` | `N*Vc*(omega x rhat)` |
| 速度/位置反馈 `a_vel` | 有 | 无 |
| 目标加速度项 | PN 中不使用；APN 使用 | 无 |
| 速度控制 | `v_des` 的模，目标速度/位置项 | 独立速度规划：`max_speed` + 早期减速 |
| 机体滚转 | body-frame（B37） | body-frame（B38） |

代码：[follow/capture.py](follow/capture.py)  
配置：[capture_fixedwing_b38_ppn.yaml](configs/capture_fixedwing_b38_ppn.yaml)

PPN 保留：

- 3D PN 法向加速度；
- 垂直 PN 通道；
- 同一固定翼自动驾驶；
- 同一早期减速规划和 body-frame 滚转映射；
- 同一 25 cm 几何进入定义和 0.25 px 图像抖动。

这样比较的是**制导律本身**，而不是不同的速度/滚转实现。

## 2. 常规与复杂机动场景

场景定义：

- **routine**：`retain / surge / climb`，目标 100 m/s，追踪机初始 100 m/s，无额外干扰；
- **complex**：`turns / mixed`，目标/追踪机 100 m/s，无额外干扰；
- 每个场景 20 个种子。

### 2.1 20 种子结果

| 制导 | routine | complex | 合计 |
|---|---:|---:|---:|
| augmented PN（B37） | 179/180（99.4%） | 114/120（95.0%） | **293/300（97.7%）** |
| pure PN（B38） | 180/180（100%） | 77/120（64.2%） | **257/300（85.7%）** |

#### 结论

- **常规场景**：pure PN 已经足够，甚至达到 100/100；augmented PN 99.4%；
- **复杂机动**：pure PN 只有 64.2%，augmented PN 为 95.0%；
- 差距主要来自：
  - 无 `a_vel` 速度/位置反馈；
  - 无目标加速度/APN 项；
  - 速度/位置闭环与 PN 法向闭环的耦合；
  - 目标 turns/mixed 的持续机动。
- 因此 **augmented PN + body-frame bank + 速度规划** 仍是当前 25 cm best；纯 PN 是有效但较弱的基线。

## 3. PPO 对比

### 3.1 实验配置

- PPO 为 residual PPO；
- B38-PPO：基座 PPN，训练种子 3001，5 种子评估；
- B37-PPO：基座 augmented PN，训练种子 3001，5 种子评估；
- 训练使用现有 capture PPO curriculum；选择/评估使用相同的 25 cm 几何指标。

### 3.2 结果

| 策略 | 5 种子捕获 | routine | complex |
|---|---:|---:|---:|
| B38 pure PN | 66/75（88.0%） | 45/45 | 21/30 |
| B38 + PPO | 67/75（89.3%） | 45/45 | 22/30 |
| B37 augmented PN | 74/75（98.7%） | — | — |
| B37 + PPO | 74/75（98.7%） | — | — |

- B38 PPO 相对 B38 PPN：总计 +1/75，complex +1/30；selected PPO update 0；
- B37 PPO 与 B37 相同：74/75；本次短训练没有超过 augmented PN；
- **PPO 目前没有展示明确、稳定的优势**；
- PPO 在 complex 上有 +1 的小幅改进，但不足以弥补 PPN 与 augmented PN 之间的结构性差距；
- 现有 PPO 训练预算很小（当前 curriculum 只选出 0/8 次更新），PPO 需要更长训练、更好的奖励/复杂度课程才可能体现优势。

**PPO 的优势目前不在“替代 PN 法向项”，而在：**

- 可以在 PN 基准上学习小的残差修正；
- 在复杂场景有一点局部补偿（+1/30）；
- 但当前短训练下尚未形成稳定增益；augmented PN 的解析项更强。

## 4. 追踪机初始速度与加速能力

### 4.1 捕获结果（5 种子）

| 制导 | 初始80 | 初始100 | 初始120 | 初始125 |
|---|---:|---:|---:|---:|
| B37 augmented PN | 74/75（98.7%） | 74/75（98.7%） | 60/75（80.0%） | 47/75（62.7%） |
| B38 pure PN | 63/75（84.0%） | 67/75（89.3%） | 68/75（90.7%） | 53/75（70.7%） |

### 4.2 加速能力（B37/B38，retain，seed429101）

| 初始速度 | 达到100 m/s | 达到105 m/s | 最大加速度 |
|---|---:|---:|---:|
| 80 m/s | 1.26 s / 1.24 s | 1.74 s / 1.72 s | 15.09 m/s² |
| 100 m/s | — | 0.40 s / 0.38 s | 13.88 m/s² |
| 120 m/s | — | — | 7.66 m/s² |
| 125 m/s | — | — | -0.02 m/s² |

说明：

- 从80 m/s：从80 m/s加速到100 m/s约1.26 s，最大加速度约15.1 m/s²；
- 从100到105约0.4 s；固定翼 T/W=2.0，仍受阻力/姿态回路限制；
- 初始120/125已高于目标速度，飞行器需要减速，进入捕获包线反而更困难（B37120为80%、125为62.7%）；
- 初始120时 pure PN 反而比 augmented PN 好（90.7% vs80.0%），因为其无速度/位置反馈项、速度规划更独立；但 pure PN 的 nominal/complex 不如 augmented PN。

### 4.3 对任务设计的含义

- **加速能力不是当前瓶颈**：80→100只需约1.26 s，T/W2包线允许；
- **高速初始条件**降低20-25 cm捕获，主要原因是末端超速和相对闭合/姿态回路，而不是加速不足；
- 因此，不同初速的优化应优先使用：
  - 更早的速度匹配/减速规划；
  - 终端相对速度约束；
  - 针对初速>目标的能量管理；
  - 不应单纯继续增大推力或最大速度。

## 5. 场景/代码接口

`validate.py` 新增：

- 场景：`routine`、`complex`、`complex_hard`；
- 初速：`init80`、`init120`、`init125`；
- suites：`maneuver`、`complexity`、`speed`。

速度相关汇总新增：

- `max_accel_mps2`；
- `time_to_nominal_target_speed_s`；
- `time_to_105_mps_s`；
- `speed_at_capture_mps`。

`visualize.py` 新增 `--initial-speed`/`--target-speed`。

## 6. 复现

```bash
# PPN
python validate.py --config configs/capture_fixedwing_b38_ppn.yaml \
  --variant b33_best --suite maneuver \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b38_maneuver_ppn

# PN baseline
python validate.py --config configs/capture_fixedwing_b37.yaml \
  --variant b33_best --suite maneuver \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b38_maneuver_pn

# 初速
python validate.py --config configs/capture_fixedwing_b37.yaml \
  --variant b33_best --suite speed \
  --seeds 429101 429102 429103 429104 429105 --out runs/b38_speed_pn

# PPO residual
python batch30.py all \
  --config configs/capture_fixedwing_b38_ppn.yaml \
  --variant e3_ppo_b38_ppn --train-seed 3001 \
  --out runs/b38_ppo_s3001 --seeds 429101 429102 429103 429104 429105
```

## 7. 结论

1. **纯 PN 足够处理 routine 场景**（100%），但在 complex 机动下显著下降（64.2%）；
2. **augmented PN/body-frame/速度规划仍是复杂场景的主算法**（complex 95%）；
3. **当前短训练 PPO 没有稳定优势**：B38 PPO 比 B38 PPN 只多 +1/75（complex +1/30），B37 PPO 与 B37 相同；PPO selected update为0/8；
4. PPN 的独特优势是**高速初速**（初始120/125优于augmented PN），但其 nominal/complex 整体仍较差；
5. 初始加速能力约15 m/s²，80→100约1.26 s，不是主要瓶颈；真正问题是高速/高目标速度的减速和末端相对闭合；
6. 后续若要体现 PPO 优势，应：
   - 加长 PPO 训练和多训练种子；
   - 在 complex/maneuver 上做课程和奖励设计；
   - 用 PPO 学习 PN 的残差/切换（而不是替代法向项）；
   - 对比 PPN/PN/PPO 在噪声、延迟、初始速度混合场景下的表现。
