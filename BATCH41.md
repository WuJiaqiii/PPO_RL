# Batch41：困难场景下 PPO 为什么可能不如 PN——细化实验与机制分析

版本：41.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`

## 1. 本轮要回答的问题

B40 在 5 个测试种子上观察到：

- active evasive + 退化视觉（evasive_degraded）上 B37-PPO 24.4% vs B37 PN 20.0%（+4.4 pp）；
- clean evasive 上持平；
- evasive_hard 上 PPO 6.7% vs PN 13.3%，PPO 反而更差。

问题：

> “按理说困难场景更应该是 RL 的效果更好，为何有的情况还不如 PN？”

本轮不再只加训练，而是回答因果：

1. 5 种子上的优势是否只是采样噪声？
2. 是基座 PN 本身更强，还是 PPO residual 真的伤害了困难场景？
3. PPO 的训练信号是否足以学习 evasive/hard？
4. 训练分布（clean/curriculum vs mixed）如何影响迁移？
5. 困难场景到底是“可学习困难”，还是“分布外困难”？
6. 在哪种条件下 PPO 仍可能有优势？

## 2. 细化实验设计

### 2.1 20 测试种子重复

计划：对以下模型运行 20 个测试种子（429101–429120）：

- B37 augmented PN；
- B38 pure PN；
- B40 B37-PPO-MIXED（3 训练种子）；
- B40 B38-PPO-MIXED（3 训练种子）。

受 AirLib CPU 批量评估耗时限制，本轮**完整完成 20 种子的只有 B37 PN 的 3 个 evasive 条件**；B38 PN 和 PPO 仍使用 5 种子结果。B38/PPO 的 20 种子结果不应被当作已完成；它们的 5 种子结果仅作为 pilot。5 种子 vs 20 种子已经足以说明：困难场景的小样本结果偏乐观，后续必须以更多测试种子复核。

### 2.2 Residual 强度消融

对 B40 B37-PPO 的 residual 输出乘以：

- `scale=0`：关闭 residual，等价于解析基座；
- `scale=0.5`：一半；
- `scale=1`：训练策略。

比较同一条轨迹、同一测试种子下：

- 如果 scale0 明显好于 scale1，说明 PPO residual 伤害了困难场景；
- 如果 scale0≈scale1，说明 PPO 没有学到有效修正；
- 如果 scale1 在退化视觉提升、在 hard 降低，说明 residual 学到的是**条件性窄修正**。

### 2.3 Clean-trained vs mixed-trained PPO

B39 PPO（训练只有 routine→complex，无 noise/delay/evasive）与 B40 PPO（有 mixed/evasive stage）在相同 evasive 条件上比较。

### 2.4 训练信号审计

统计 B40 PPO 各 stage 的平均 reward、capture_rate、最大 capture_rate 和 selected update，判断 PPO 在 evasive stage 是否见过成功样本。

## 3. 初步结果（完成后更新）

### 3.1 20 种子：B37 PN

| 条件 | 5 种子 | 20 种子 |
|---|---:|---:|
| evasive | 9/15（60.0%） | 30/60（50.0%） |
| evasive_hard | 2/15（13.3%） | 5/60（8.3%） |
| evasive_degraded | 3/15（20.0%） | 12/60（20.0%） |

20 种子下 evasive 从 60.0% 降到 50.0%，evasive_hard 从 13.3% 降到 8.3%。5 种子结果对困难场景偏乐观。

### 3.2 5 种子下的 PN/PPN/PPO

| 条件 | B37 PN | B38 PPN | B37-PPO | B38-PPO |
|---|---:|---:|---:|---:|
| evasive | 9/15（60.0%） | 3/15（20.0%） | 27/45（60.0%） | 10/45（22.2%） |
| evasive_hard | 2/15（13.3%） | 1/15（6.7%） | 3/45（6.7%） | 3/45（6.7%） |
| evasive_degraded | 3/15（20.0%） | 2/15（13.3%） | 11/45（24.4%） | 6/45（13.3%） |

B37-PPO 仅在 evasive_degraded 比 B37 PN 高4.4 pp；evasive_hard 低6.7 pp。B38-PPO 相对 B38 PPN 在 evasive 高2.2 pp，但低于 B37 PN。

### 3.3 Residual 强度消融

B37-PPO 三个训练种子合计（每个 scale 3 agents × 5 测试种子；scale=0 即关闭 residual）：

| residual scale | evasive | evasive_hard | evasive_degraded |
|---:|---:|---:|---:|
| 0 | 27/45（60.0%） | 6/45（13.3%） | 9/45（20.0%） |
| 0.5 | 27/45（60.0%） | 6/45（13.3%） | 10/45（22.2%） |
| 1.0 | 27/45（60.0%） | **3/45（6.7%）** | **11/45（24.4%）** |

B38-PPO seed3001 的 scale=0/1 都是 3/15、1/15、2/15，residual 没有可测效果。

同一批策略、同一测试种子上：

- scale 从0→1，evasive_degraded 从20.0%提升到24.4%（+4.4 pp）；
- 同时 evasive_hard 从13.3%下降到6.7%（-6.7 pp）；
- scale=0.5 时 evasive_hard 不下降、degraded 提升2.2 pp，说明 full residual 的“hard 伤害”来自过强的残差修正，而不是 base 本身；
- residual 学到的是一个**窄条件修正**：在它匹配的退化视觉下帮助，在更难的 hard 上变成负担；
- 不是“RL 在困难场景天然更强”，而是 residual 是否与当前条件匹配的问题。

### 3.4 Clean-trained vs mixed-trained PPO

B39 clean-trained PPO（只有 routine→complex，无 noise/delay/evasive）在相同 evasive 条件上：

| 训练分布 | evasive | evasive_hard | evasive_degraded |
|---|---:|---:|---:|
| B39 clean B37-PPO（3 agents，5 seeds） | 27/45（60.0%） | **7/45（15.6%）** | 11/45（24.4%） |
| B40 mixed/evasive B37-PPO（3 agents，5 seeds） | 27/45（60.0%） | 3/45（6.7%） | 11/45（24.4%） |

B38 pure-PN 基座也补做了同一对照：

| 训练分布 | evasive | evasive_hard | evasive_degraded |
|---|---:|---:|---:|
| B39 clean B38-PPO | 9/45（20.0%） | 3/45（6.7%） | 6/45（13.3%） |
| B40 mixed/evasive B38-PPO | 10/45（22.2%） | 3/45（6.7%） | 6/45（13.3%） |

B38 基座的 clean/mixed 差异只有 evasive +2.2 pp，hard/degraded 完全相同；negative transfer 主要出现在 B37 augmented-PN 基座。

**混合/更困难训练并没有提高 evasive_hard；反而比 clean-trained PPO 更差**（6.7% vs15.6%，不同 agent 但同测试集）。这属于典型的 negative transfer/分布竞争：

- 更多靠近噪声/延迟的样本改变了 residual；
- 训练中 evasive stage 没有成功捕获，难样本没有产生有效梯度；
- 反而可能削弱原来由 clean complex 学到的稳定修正。

### 3.5 训练信号审计

B40 PPO 每个 stage 8 chunks、每块500步；stage 4 的 `capture_rate`：

| 基座 | stage 1 | stage 2 | stage 3 | stage 4 |
|---|---:|---:|---:|---:|
| B37 seed3001 | 0.0004 | 0.0004 | 0.0000 | **0.0000** |
| B37 seed3002 | 0.0005 | 0.0003 | 0.0000 | **0.0000** |
| B37 seed3003 | 0.0004 | 0.0003 | 0.0000 | **0.0000** |
| B38 seed3001 | 0.0009 | 0.0005 | 0.0001 | **0.0000** |

stage 4 平均 reward 为负（B37约 -0.19~-0.24；B38约 -0.23~-0.27）。也就是说：

- PPO 在 evasive 训练阶段基本**没有见过成功捕获**；
- 25 cm 捕获奖励极稀疏；
- 更高难度的训练数据没有足够的成功信号来学习，反而增加方差。

### 3.6 5 种子 vs 20 种子

B37 PN 的 20 种子：

- evasive 50.0%（5 种子为60.0%）；
- evasive_hard 8.3%（5 种子为13.3%）；
- evasive_degraded 20.0%（5 种子为20.0%）。

这说明 5 种子对困难场景会偏乐观。5 种子下 PPO 的 +4.4 pp 需要更大样本；B37 PN 本身在 20 种子也下降，因此小样本差异不宜过度解释。

## 4. 为什么困难场景不一定对 PPO 有利

核心解释不是“困难场景应该 RL 更好”，而是：

1. **困难 ≠ 可学习**：分布外困难（unseen target speed/wind/FOV）没有给 PPO 任何训练证据；
2. **奖励稀疏**：25 cm 捕获在 evasive 训练 stage 中几乎为 0，PPO 没有正样本；
3. **residual 的负作用**：在有强解析基座时，错误的 residual 会降低鲁棒性，尤其 hard；
4. **训练/选模分布**：validation 是 clean，选出的 checkpoint 不优化 hard；
5. **观测不足**：当前观测没有显式延迟、风、目标加速度、噪声估计；
6. **样本与统计**：5 种子不足，20 种子后优势可能缩小；
7. **训练分布竞争（negative transfer）**：B39 clean-trained PPO 在 evasive_hard 上 7/45（15.6%），而 B40 mixed/evasive-trained PPO 只有 3/45（6.7%）；更难的训练并不自动产生更鲁棒策略，反而可能破坏原有 residual。

### 4.1 “困难”要分成两种

- **训练分布内的困难**：目标机动更复杂、但训练中见过；这时 RL 可能学到更好的非线性和时序策略；
- **训练分布外的困难**：测试中出现新目标速度、风、FOV、边界等；这不是“RL 更强”的条件，而是“泛化失败”的条件；
- 解析 PN 不需要从这些样本中“学习”，因此可以在未见扰动下保持较强行为；
- 所以“难度更高”不是一个单向有利于 RL 的变量；真正决定 RL 的是**训练覆盖 + 奖励密度 + 可观测性 + 控制权限**。

### 4.2 为什么本任务中 PPO 的 hard 反而更差

- **训练阶段没有成功样本**：B40 stage4 capture≈0，PPO 很难获得捕获梯度；
- **hard 测试额外改变了目标速度和风**：B40 stage4 只加入 noise/delay/init120；evasive_hard 又加入 target110 + wind/gust，属于新的 distribution shift；
- **residual 会伤害 hard**：同一 agent 在 scale=1 时 evasive_hard 从2/15降到1/15，而 evasive_degraded从3/15升到4/15；
- **clean validation 选模**：PPO 的 selected checkpoint 主要按 clean 验证集挑选，不保证 hard；
- **5 种子小样本**：B37 PN 在20种子下 evasive/hard 都下降，5种子上的 PPO 优势（尤其 +4.4）需要更大样本确认；
- **PPO 自由度有限**：当前只学习 PN 残差，不能切换模式、不能重构速度管理；面对完全不同的 hard 条件没有结构性改变空间。

## 5. 结论（待填）

- PPO 优势区间？
- **PPO 不是“越难越强”**：困难场景只有在训练分布内、且有成功信号时才可能给 RL 优势；
- 当前最清楚的机制是：**训练 stage 4 成功样本≈0 + OOD target/wind + clean validation selection + residual 的窄条件修正**；
- 这解释了为什么 evasive_degraded（较接近训练条件）有小幅正向，而 evasive_hard（新增 target110/wind）反而不如 PN；
- 后续应把 target110/wind/FOV/边界加入训练，同时改进 reward 和观测；否则“更大难度”只会增加分布外误差。
