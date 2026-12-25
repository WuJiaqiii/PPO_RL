# Fixed-wing first-entry tracking：累计结果与当前最好配置

本文件整理 B31–B42 的固定翼目标跟踪/首次进入实验结果。当前主线不再是 PN/PPO 对比，而是：

- 25 cm 几何首次进入（主任务）；
- 1 m 可见首次进入（早期 1 m 任务）；
- 当前最好控制器：**B37-B**（25 cm）；
- 场景扩展与大批量验证：**B42**。

## 1. 当前最好结果

### 25 cm 几何首次进入

| 项目 | 结果 |
|---|---:|
| 控制器 | **B37-B**：augmented PN + body-frame bank + `bank_gain=1.8` + delay compensation |
| 20 种子 nominal | **296/300（98.7%）** |
| 12 个混合/困难场景（20 种子） | 82.7% |
| B37 25 cm nominal | 296/300（98.7%） |
| B37-B 25 cm nominal | 296/300（98.7%） |
| 1 m B33 | 150/150（100%，visible） |

### B37-B 20 种子 × 8 场景（历史基线）

| 条件 | 结果 |
|---|---:|
| nominal | 296/300（98.7%） |
| delay1（20 ms） | 247/300（82.3%） |
| delay2（40 ms） | 120/300（40.0%） |
| gust/侧风 | 272/300（90.7%） |
| image noise 1 px | 254/300（84.7%） |
| gimbal degradation | 296/300（98.7%） |
| initial 120 m/s | 231/300（77.0%） |
| target 110 m/s | 269/300（89.7%） |
| 合计 | 1985/2400（82.7%） |

## 2. 批次摘要

| Batch | 内容 | 主要结果 |
|---|---|---|
| B31–B32 | 固定翼早期接近、gimbal、速度规划 | 建立 1 m 框架 |
| B33 | 1 m 可见捕获 | 150/150 |
| B34 | 1 m 干扰与验证 | 1 m 稳健 |
| B35 | 25 cm 几何 | nominal 240/300（80.0%） |
| B36-A | 目标丢失重捕获 | 无增益 |
| B36-B | 执行器延迟补偿 | delay 小增益 |
| B37 | body-frame bank + `bank_gain=1.8` | **25 cm nominal 296/300（98.7%）** |
| B37-B | B37 + delay compensation | 8 场景 1985/2400（82.7%） |
| B38 | pure PN / PPN 对比 | routine 100%，complex 64.2% |
| B39 | 多训练种子/课程/复杂 PPO | PPO 无稳定优势 |
| B40 | evasive、退化视觉、混合域 PPO | PPO 仅在 evasive_degraded 小幅 +4.4 pp |
| B41 | 20 种子复核、residual scale、迁移 | 5 种子高估困难场景；full residual 对 hard 有害 |
| **B42** | **场景扩展 + 大批量验证** | 36 条件 × 20 种子，5214/8160（63.9%） |

## 3. 重要说明

- 25 cm 任务按**几何首次进入**计分，`require_visible:false`，不要求捕获瞬间目标可见；
- 1 m B33 是历史主任务，1 m visible 150/150；
- B38/B39/B40/B41 的 PN/PPO 对比仅作为机制分析，不再是当前主线；
- PPO 实验显示：25 cm 捕获奖励稀疏、困难场景训练失败、residual 对 hard 有负作用；
- 当前交付/性能以 **B37-B** 为准。

## 4. B42 新增

B42 在 25 cm 主任务上扩展：

- 3 个新目标族：`weave`、`break`、`pop`；
- 初速 60/80/120/125 m/s；
- 目标速度 80/110/120 m/s；
- 延迟 20/40/60 ms；
- 噪声 1/2 px；
- 风/阵风、gimbal 退化；
- 初始 roll/pitch/yaw、初始偏移；
- 混合 hard 条件、evasive/weave/break/pop hard 条件。

B42 结果（20 种子的 25 cm B37-B）：

- core（20 条件）：3313/4740（69.9%）；
- stress（16 条件）：1901/3420（55.6%）；
- 合计 5214/8160（63.9%）；
- 强项：nominal 98.7%、routine 99.4%、complex 95.0%、init80 99.7%、gimbal_low 98.7%；
- 主要瓶颈：target120 11.3%、target80 58.0%、delay2 40.0%、delay3 19.7%、yaw30 18.0%、evasive 50.0%、break 60.0%、mixed_hard 9.3%。

大规模结果、失败分析、图表与代表性可视化见 [BATCH42.md](BATCH42.md)。
