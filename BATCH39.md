# Batch39：多训练种子、复杂机动课程与混合困难场景下的 PPO 对比

版本：39.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（统一分支，未新建）

## 1. 实验规划

### 1.1 目标

回答三个问题：

1. 多训练种子 + 更长训练是否能缩小 PPO 与解析制导的差距？
2. 在复杂机动（turns/mixed）上做 routine→complex 课程，PPO 是否更能适应？
3. 在延迟、图像噪声、不同初始速度混合的高难场景下，PPO 相对 pure PN / augmented PN 的优势区间在哪里？

### 1.2 训练设计

两个基座：

- `B37-PPO-CURRICULUM`：augmented PN 基座；
- `B38-PPO-CURRICULUM`：pure PN 基座。

每个基座训练 3 个种子（3001/3002/3003），共 6 个 PPO agent。

课程（curriculum）：

| stage | 目标族 | 深度 | rounds |
|---|---|---|---:|
| 1 | `retain/surge/climb`（routine） | 100/250 | 1 |
| 2 | `turns/mixed`（complex） | 60/150/250 | 1 |
| 3 | `turns/mixed`（complex，继续） | 60/150/250 | 1 |

训练预算：

- 原先：2 rounds × 4 chunks = 8 次 PPO 更新；
- 现在：3 rounds × 8 chunks = **24 次 PPO 更新**；
- 每块 500 步，单种子约 1 分钟（AirLib CPU）；
- PPO 仍为 residual PPO；只改变基座/训练课程/数据预算；
- 验证沿用全族 3 深度、25 cm 几何指标；
- 测试使用 5 个独立种子（429101–429105）。

### 1.3 评估场景

新增 `mixed` suite（10 个条件）和 `mixed_complex` suite：

| 条件 | 目标族 | 干扰 |
|---|---|---|
| nominal | all | 无 |
| delay1 | all | 20 ms 延迟 |
| delay2 | all | 40 ms 延迟 |
| noise1 | all | 1 px 图像噪声 |
| init80 | all | 初始 80 m/s |
| init120 | all | 初始 120 m/s |
| init125 | all | 初始 125 m/s |
| mixed_combo | all | init120 + 1 px + delay1 |
| mixed_hard | all | init120 + target110 + 1 px + delay2 + 风/阵风 |
| mixed_high | all | init125 + 1 px + delay1 + 阵风 |
| complex | turns/mixed | 无 |
| complex_hard | turns/mixed | init120 + target110 + 1 px + delay1 + 风/阵风 |

评估用 `mixed_eval.py` 加载 residual PPO checkpoint，其他场景走同一个 `evaluate_capture`。

## 2. 基线与解析制导

### 2.1 routine / complex（20 种子）

| 制导 | routine | complex | 合计 |
|---|---:|---:|---:|
| B37 augmented PN | 179/180（99.4%） | 114/120（95.0%） | 293/300（97.7%） |
| B38 pure PN | 180/180（100%） | 77/120（64.2%） | 257/300（85.7%） |

### 2.2 困难场景（5 种子）

| 条件 | B37 augmented PN | B38 pure PN |
|---|---:|---:|
| complex | 30/30（100%） | 21/30（70.0%） |
| complex_hard | 7/30（23.3%） | 0/30（0%） |
| mixed_hard (all families) | 3/75（4.0%） | 22/75（29.3%） |

**重要发现：**

- augmented PN 在 clean complex 上最好（95%），但一旦叠加初始速度/延迟/噪声，复杂 hard 掉到 23.3%；
- pure PN 在 clean complex 上较弱（64.2%），但在 **mixed_hard 上反而 29.3% vs augmented PN 4.0%**；
- 说明 augmented PN 的速度/位置反馈对 clean 末端精度有利，但对复合扰动和高速初条件不够鲁棒；pure PN 的速度规划更独立；
- 两种解析制导各有优势区间，没有单一制导覆盖全部条件。

## 3. PPO 结果

### 3.1 复杂机动（5 种子）

| 策略 | complex | complex_hard |
|---|---:|---:|
| B37 augmented PN | 30/30（100%） | 7/30（23.3%） |
| B37 + PPO（3 训练种子合计） | 90/90（100%） | 20/90（22.2%） |
| B38 pure PN | 21/30（70.0%） | 0/30 |
| B38 + PPO（3 训练种子合计） | 61/90（67.8%） | 0/90 |

- B37-PPO 没有提升 complex_hard（22.2% vs23.3%）；
- B38-PPO 在 complex 反而略低于 pure PN（67.8% vs70.0%）；
- curriculum 并没有把 PPO 推过解析基线。

### 3.2 混合困难场景（3 训练种子 × 5 测试种子）

| 条件 | B37 PN | B38 pure PN | B37-PPO | B38-PPO |
|---|---:|---:|---:|---:|
| nominal | 98.7% | 89.3% | 98.7% | 89.3% |
| delay1 | 73.3% | 84.0% | 73.3% | 84.0% |
| delay2 | 34.7% | 52.0% | 35.6% | 52.0% |
| noise1 | 86.7% | 84.0% | 86.7% | 84.0% |
| init80 | 98.7% | 84.0% | 99.1% | 84.0% |
| init120 | 80.0% | 90.7% | 80.0% | 90.7% |
| init125 | 62.7% | 70.7% | 64.0% | 70.7% |
| mixed_combo | 16.0% | 30.7% | 15.6% | 30.7% |
| mixed_hard | 4.0% | 29.3% | 5.3% | 29.8% |
| mixed_high | 13.3% | 28.0% | 13.3% | 28.9% |

PPO 相对各自基座的变化都只有 0–1 个百分点：

- B37-PPO：init80 +0.4 pp、init125 +1.3 pp、mixed_hard +1.3 pp、mixed_combo -0.4 pp；
- B38-PPO：mixed_hard +0.5 pp、mixed_high +0.9 pp，其余与 B38 pure PN 持平或-0.2 pp；
- **没有任何条件上 PPO 稳定超过 B37/PPN 中的更好者**；
- 所有增益都远小于 PPN 相对 PN 的混合场景优势（例如 mixed_hard 29.3% vs 4.0%）。

**没有关键场景上的结构性增益。**

## 4. 训练行为

- 6 个 PPO agent 中：
  - B37：seeds 3001/3002/3003 选中更新 24/0/0；
  - B38：seeds 3001/3002/3003 选中更新 24/0/8；
- 多个 agent 在验证集上没有超过初始化残差，直接选中 update 0；
- 加长训练没有体现稳定收益；
- 解析基座较强时，25 cm 捕获奖励非常稀疏，residual PPO 的局部修正空间小；
- curriculum 只覆盖 clean complex，没有显式训练延迟、噪声、初速混合分布；因此 mixed-hard 的鲁棒性仍由 pure PN 提供。

## 5. PPO 优势区间总结（当前证据）

### 5.1 相对解析制导

在本轮全部实验里：

- 相对 B37 augmented PN：PPO 仅在个别高初速/复合 hard 条件有 **约 +1 pp、种子间不稳定**；complex_hard 反而略低；
- 相对 B38 pure PN：B37-PPO 在混合场景明显更差；B38-PPO 只有 mixed_hard +0.5 pp、mixed_high +0.9 pp，其余持平；complex 下降；
- 相对最佳解析：最大 +0.89 pp，complex_hard -1.11 pp，其余 0；
- 相对两者中的最好者：**没有任何条件稳定超过 max(PN, PPN)**。

### 5.2 当前可定义的 PPO 优势区间

按现有结果，PPO 的优势区间是**空集/极窄局部**：

- **可接受区间**：nominal、noise1 等解析基座已经很强的区域，PPO 能保持基线；
- **微弱局部**：high-init（init80/init125）、mixed_hard 的相对 PN 残差（+0.4~1.3 pp），但 PPN 仍明显更强；
- **B38-PPO 的微弱局部**：mixed_hard +0.5 pp、mixed_high +0.9 pp，均 <1 pp，未达到稳定优势；
- **不具备优势**：delay1/2、init120、mixed_combo、mixed_hard 的绝对性能；complex_hard 全部低；
- **PPO 目前更像“残余修正器”**，不是提高鲁棒性或复杂机动的有效机制。

### 5.3 数值化优势区间

以“最佳解析方法（B37 PN 与 B38 PPN 的较大者）”为分母，PPO 在 12 个条件中的最佳增益：

- 最大增益：**+0.89 pp**（B38-PPO, mixed_high）；
- 其余正增益：+0.44 pp（B37-PPO, init80；B38-PPO, mixed_hard）；
- complex_hard：**-1.11 pp**；
- 其余条件均为 0。

明细：[ppo_advantage.csv](visuals/validation_b39/ppo_advantage.csv)。在 5 测试种子 × 3 训练种子下，这些差异均小于1个百分点，不构成稳定优势。

### 5.4 解释

1. 25 cm 捕获信号稀疏，解析 PN 基座已接近当前控制/几何极限；
2. 现有 reward 主要是 capture bonus/progress，缺少对延迟、噪声、初速分布的训练激励；
3. PPO 训练分布只有 clean ideal profiles，验证/测试却加入分布外混合扰动；
4. 观测中未显式包含延迟/噪声/风场估计；residual action 难以学习鲁棒速度调节；
5. 复杂机动课程只把目标族从 routine 换成 complex，没有把 mixed-hard 加入训练课程。

## 6. 后续建议

1. **训练分布**：把 delay1/2、noise1、init80/120/125、mixed_combo/hard 作为 PPO 训练课程的一部分，而不是只在测试出现；
2. **观测/动作**：将延迟估计、风场/图像噪声统计、目标加速度、当前速度余量显式输入；让 PPO 控制 speed/approach，而不仅是 PN 残差；
3. **奖励**：对 mixed-hard、安全包线、时间/能量、速度匹配做课程化 shaping；
4. **网络/算法**：提高 PPO 训练种子与验证种子，当前 6 agent 的 update 0 占比高，需确认是训练不充分还是奖励无梯度；
5. **PPO 定位**：先用 PPO 学习**模式切换/速度管理**，再学习 PN 残差；不要期待它替代解析法向项；
6. **比较口径**：后续应固定“同一训练种子、同一测试种子、同一扰动集合”，并报告 Wilson CI 与跨种子方差。

## 7. 复现

```bash
# 课程训练（3 seeds，示例 seed3001）
python batch30.py all \
  --config configs/capture_fixedwing_b37_ppo_curriculum.yaml \
  --variant e3_ppo_b37 --train-seed 3001 \
  --out runs/b39_ppo_b37_s3001_curriculum --seeds 429101 429102 429103 429104 429105

# 混合困难评估
python mixed_eval.py \
  --config configs/capture_fixedwing_b37_ppo_curriculum.yaml \
  --variant e3_ppo_b37 --suite mixed \
  --seeds 429101 429102 429103 429104 429105 \
  --training runs/b39_ppo_b37_s3001_curriculum/e3_ppo_b37/all/training \
  --name B37_PPO_s3001 --out runs/b39_mixed
```

配置文件：

- `configs/capture_fixedwing_b37_ppo_curriculum.yaml`
- `configs/capture_fixedwing_b38_ppn_ppo_curriculum.yaml`
