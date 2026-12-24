# Batch40：综述约束下的主动目标、退化视觉与混合域 PPO

版本：40.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（统一分支，未新建）

## 1. 综述结论如何改变实验计划

参考《强化学习与比例导引法对比研究综述》（2026-12-25）的核心结论：

- RL 的优势是**有条件的**：目标主动/学习型机动、受限场地、退化视觉、延迟/动力学不确定性下可能更好；
- 目标悬停或理想观测时，优势可能消失，甚至反转；
- 固定翼研究中，带噪窄视场下学习策略较强，理想 180° 视场下 PN 后期可能领先；
- 现有证据中“历史信息”和“视觉主动跟踪”不能自动等同为 RL 独有优势；
- 不能用一个跨论文的提升百分比概括。

B39 的结果已经显示：

- augmented PN 适合 clean complex（95.0%）；
- pure PN 适合 mixed-hard（29.3% vs PN 4.0%）；
- PPO 没有稳定超过解析法。

因此，B40 不再只是在 clean complex 上增加训练，而是按综述的两个关键条件调整：

1. **目标主动/规避机动**：增加 open-loop `evasive` 目标族（高频率、较大幅度的 lateral jinking + vertical jink），作为学习型目标的近似；
2. **视觉/时序退化**：评估 `gimbal_low + noise1 + delay1` 的 `evasive_degraded` 条件；
3. **训练分布与测试分布对齐**：在 PPO 课程中加入噪声、延迟、初速 120 的混合域，而不是只在 clean 分布上训练；
4. **更长、多种子**：4 个 stage × 8 chunks = 32 次 PPO 更新，两个基座 × 3 个训练种子。

仍保留的边界：

- `evasive` 仍是**预生成 open-loop 规避轨迹**，不是在线反应式/学习型对抗目标；
- 本轮没有正式加入小场地/边界压力场景（综述中场地边界是一个独立证据轴）；
- 不能把 B40 的结果外推为“面对任意学习型目标 PPO 都更好”。

## 2. 训练设计

基座：

- B37-PPO-MIXED：augmented PN 基座；
- B38-PPO-MIXED：pure PN 基座。

每个基座训练 3 个种子（3001/3002/3003），共 6 个 agent。

| stage | 目标族 | 传感器/执行器/初速 |
|---|---|---|
| 1 | routine (`retain/surge/climb`) | clean |
| 2 | complex (`turns/mixed`) | clean |
| 3 | complex (`turns/mixed`) | noise 1 px + delay1 + initial 120 |
| 4 | evasive | noise 1 px + delay1 + initial 120 |

每 stage 8 chunks × 10 s；共 32 次 PPO 更新/种子。PPO 仍为 residual PPO；所有解析控制器用同一 AirLib 固定翼、25 cm 几何进入、body-frame bank 和相同速度规划。

训练结果（选中 update）：

| 基座 | seed3001 | seed3002 | seed3003 |
|---|---:|---:|---:|
| B37-PPO-MIXED | 16 | 0 | 32 |
| B38-PPO-MIXED | 32 | 24 | 8 |

## 3. 主动规避与退化视觉

### 3.1 解析基线（5 测试种子）

| 条件 | B37 augmented PN | B38 pure PN |
|---|---:|---:|
| evasive | 9/15（60.0%） | 3/15（20.0%） |
| evasive_hard | 2/15（13.3%） | 1/15（6.7%） |
| evasive_degraded | 3/15（20.0%） | 2/15（13.3%） |
| 合计 | 14/45（31.1%） | 6/45（13.3%） |

- 在 open-loop evasive 上，**augmented PN 明显优于 pure PN**；
- 说明 B39 的“pure PN 在 mixed 更鲁棒”不能直接外推到主动规避；
- augmented PN 的 clean 速度/位置反馈对强机动侧向误差仍然有价值。

### 3.2 B40 PPO（3 训练种子 × 5 测试种子）

| 条件 | B37-PPO-MIXED | B38-PPO-MIXED |
|---|---:|---:|
| evasive | 27/45（60.0%） | 10/45（22.2%） |
| evasive_hard | 3/45（6.7%） | 3/45（6.7%） |
| evasive_degraded | **11/45（24.4%）** | 6/45（13.3%） |

对照：

- B37-PPO 相对 B37 PN：
  - evasive 60.0% vs60.0%：持平；
  - evasive_hard 6.7% vs13.3%：下降6.7 pp；
  - **evasive_degraded 24.4% vs20.0%：+4.4 pp**。
- B37-PPO-MIXED 的 clean nominal 为 75/75（100.0%），高于 B37 PN 的 74/75（98.7%）；但 clean 提升不代表混合/规避场景提升。
- B38-PPO 相对 B38 PN：
  - evasive 22.2% vs20.0%：+2.2 pp；
  - evasive_hard 6.7% vs6.7%：持平；
  - evasive_degraded 13.3% vs13.3%：持平。

### 3.3 与综述的一致性

- 综述预测：**退化视觉/窄视场、噪声、延迟下 RL 更可能体现优势**；
- B40 观察到的唯一正向优势区间是 **evasive_degraded** 上的 B37-PPO：24.4% vs20.0%（+4.4 pp，B38 为13.3%）；
- 在 clean evasive 上 PPO 与 PN 持平，在 evasive_hard 上反而下降；
- 这与综述“优势有条件、目标/观测条件会改变排名”一致；
- 但增益只有 **+4.4 pp**，且基于 3 训练种子/5 测试种子，不能证明统计显著，更不代表强鲁棒性。

## 4. 混合域训练与混合场景

B40 训练中加入了 delay1 + noise1 + initial120，并增加了 evasive stage。

B37-PPO-MIXED 在 `mixed` suite 上（3 训练种子 × 5 测试种子）：

| 条件 | B37 PN | B37-PPO-MIXED |
|---|---:|---:|
| nominal | 98.7% | **100.0%** |
| delay1 | 73.3% | 72.9% |
| delay2 | 34.7% | 36.9% |
| noise1 | 86.7% | 85.3% |
| init80 | 98.7% | **100.0%** |
| init120 | 80.0% | 79.1% |
| init125 | 62.7% | 66.2% |
| mixed_combo | 16.0% | 15.1% |
| mixed_hard | 4.0% | 8.0% |
| mixed_high | 13.3% | 12.0% |

- 混合域训练让 B37-PPO 的 nominal 提升到100%，mixed_hard 略升；
- 但 **mixed 场景仍由 pure PN 主导**（B38 PPN：mixed_hard 29.3%）；
- B40-B38 PPO 的 evasive 结果未超过 B38 pure PN；
- B40-B38 PPO 在 mixed 上（3 训练种子）与 B38 PPN 基本一致，个别条件 ±1 pp：nominal 89.8%、delay1 84.9%、delay2 51.1%、noise 84.0%、init80 83.6%、init120 90.7%、init125 71.6%、mixed_combo 30.7%、mixed_hard 28.9%、mixed_high 29.3%；没有结构性优势；
- **没有任何条件证明 mixed 场景 PPO 优势**。

## 5. PPO 优势区间（B40 更新）

结合 B39/B40：

- **有条件的窄优势**：`evasive_degraded`（主动规避 + 退化视觉），B37-PPO +4.4 pp；这是最符合综述预期的区间；
- **持平**：clean evasive、部分 nominal/init80；
- **不具备优势**：clean complex、mixed-hard、evasive_hard、delay2、init120；
- **无法确认**：在线学习型目标、场地边界、有限观测/历史信息、真正的窄视场（本轮只有 gimbal_low，不是 FOV 缩小）。

### 结论

1. 综述把方向从“继续堆 clean PPO”改成了“主动规避 + 退化视觉 + 混合域训练”；
2. B40 找到一个小的条件性优势区间（evasive_degraded），但只有 +4.4 pp，不稳健；
3. **PPO 仍不是优于解析 PN/PPN 的通用方案**；其价值目前更像“在退化视觉 + 主动目标下补一点残差”；
4. 若要形成可信的 RL 优势区间，需要：
   - **在线反应式/学习型目标**，而不是 open-loop evasive；
   - **窄 FOV** 与噪声解耦，而不是仅 gimbal rate 限制；
   - 场地边界训练/测试；
   - 固定观测权限，同样含噪输入；
   - 多种子+更多测试种子与 CI；
   - 让 PPO 控制速度/模式切换，而不只是 PN 残差。

## 6. 复现

```bash
# 主动规避/退化视觉基线
python validate.py --config configs/capture_fixedwing_b37.yaml \
  --variant b33_best --suite evasive --seeds 429101 429102 429103 429104 429105 \
  --out runs/b40_evasive_pn2

# 混合域 PPO 训练（4 stage × 32 updates）
python batch30.py all \
  --config configs/capture_fixedwing_b37_ppo_mixed.yaml \
  --variant e3_ppo_b37 --train-seed 3001 \
  --out runs/b40b_ppo_b37_s3001 --seeds 429101 429102 429103 429104 429105

# PPO 评估
python mixed_eval.py \
  --config configs/capture_fixedwing_b37_ppo_mixed.yaml \
  --variant e3_ppo_b37 --suite evasive \
  --seeds 429101 429102 429103 429104 429105 \
  --training runs/b40b_ppo_b37_s3001/e3_ppo_b37/all/training \
  --model last --name B37_MIXEDPPO_last_s3001 --out runs/b40b_eval
```

配置：

- `configs/capture_fixedwing_b37_ppo_mixed.yaml`
- `configs/capture_fixedwing_b38_ppn_ppo_mixed.yaml`
- 目标族：`follow/fixedwing_motion.py` 中 `evasive`
- 条件/suite：`validate.py` 中 `evasive`, `evasive_hard`, `evasive_degraded`, `evasive` suite
