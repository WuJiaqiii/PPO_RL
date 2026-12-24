# Batch30 实验结果

> 后续 Batch31 修正了一个重要实现问题：Batch30 的 shadow 在 world/body 模式下使用的是图像误差而不是真值目标；Batch31 已改为真值并增加 3D 垂直 PN/APN。Batch31 中 `e1_apn` 2D→3D 的配对结果是 +32/-4 回合，`e2_gimbal_apn` 达到 69/75。Batch30 中“PN/APN 没有收益”的结论仅适用于当时的 2D 侧向实现，不能外推到 3D 实现。详见 [BATCH31.md](BATCH31.md)。

日期：2026-12-24

实验目录：

- E0/E1/E2：`runs/b30_ablation/<variant>/full/`
- E3：`runs/b30_ablation_e3_s3001/`、`runs/b30_ablation_e3_s3002/`、`runs/b30_ablation_e3_s3003/`

配置：固定翼 AirLib 模型，T/W=2.0；目标 100 m/s；追踪机初始 100 m/s、上限 125 m/s；10 km 场地；1 m 球首次进入；0.25 px 抖动；0 风。

数据规模：

- E0/E1/E2：5 个测试种子（429101–429105），每个 variant 75 回合（每族 15 回合）。
- E3：3 个训练种子（3001–3003），每个训练种子的测试仍为 5 个种子、75 回合；固定基线合并为 225 回合。
- 全部 E3 结果包含 `capture`、`best`、`last` 三个模型。
- 除非特别说明，表中是固定控制器（无 PPO）。

## 1. 总览

| Variant | 相机 | 制导 | 捕获 | 捕获率 | 中位捕获时间 | 均值最小距离 | 失败 |
|---|---|---|---:|---:|---:|---:|---|
| e0_fixed | world | pd | 19/75 | 25.3% | 10.72 s | 5.11 m | visibility 56 |
| e0_shadow | world | pd + shadow | 43/75 | 57.3% | 7.38 s | 2.16 m | position 32 |
| e1_pd | world | pd | 19/75 | 25.3% | 10.72 s | 5.11 m | visibility 56 |
| e1_pp | world | pp | 23/75 | 30.7% | 13.62 s | 10.66 m | visibility 52 |
| e1_pn | world | pn | 15/75 | 20.0% | 10.72 s | 4.56 m | visibility 60 |
| e1_apn | world | apn | 17/75 | 22.7% | 10.72 s | 4.63 m | visibility 58 |
| e1_terminal | world | apn_terminal | 15/75 | 20.0% | 10.72 s | 4.66 m | visibility 60 |
| e2_world | world | apn_terminal | 15/75 | 20.0% | 10.72 s | 4.66 m | visibility 60 |
| e2_body | body | apn_terminal | 17/75 | 22.7% | 10.72 s | 4.39 m | visibility 58 |
| e2_gimbal | gimbal | apn_terminal | 40/75 | 53.3% | 7.38 s | 2.45 m | visibility 35 |
| e2_gimbal_pd | gimbal | pd | 40/75 | 53.3% | 7.38 s | 2.80 m | visibility 35 |
| e2_gimbal_apn | gimbal | apn | 41/75 | 54.7% | 7.40 s | 2.42 m | visibility 34 |
| e2_gimbal_pn | gimbal | pn | 42/75 | 56.0% | 7.42 s | 2.43 m | visibility 33 |

95% Wilson 区间（关键项）：

- fixed：25.3%（16.9–36.2%）
- PP：30.7%（21.4–41.8%）
- shadow：57.3%（46.1–67.9%）
- gimbal PD：53.3%（42.2–64.2%）
- gimbal APN：54.7%（43.4–65.4%）
- gimbal PN：56.0%（44.7–66.7%）

全部非 shadow 回合的失败标签都是 `visibility`；没有超速、倾角越界、位置或速度失败（`over_cases=0`）。峰值速度约 125 m/s，峰值倾角约 59.6°，接近 60° 滚转上限。

## 2. 分目标族

| Variant | retain | surge | turns | climb | mixed |
|---|---:|---:|---:|---:|---:|
| e0_fixed | 7/15 | 5/15 | 2/15 | 5/15 | 0/15 |
| e0_shadow | 14/15 | 11/15 | 5/15 | 12/15 | 1/15 |
| e1_pd | 7/15 | 5/15 | 2/15 | 5/15 | 0/15 |
| e1_pp | 5/15 | 6/15 | 2/15 | 6/15 | 4/15 |
| e1_pn | 6/15 | 3/15 | 1/15 | 5/15 | 0/15 |
| e1_apn | 6/15 | 4/15 | 2/15 | 5/15 | 0/15 |
| e1_terminal | 6/15 | 4/15 | 1/15 | 4/15 | 0/15 |
| e2_gimbal | 14/15 | 11/15 | 3/15 | 12/15 | 0/15 |
| e2_gimbal_pd | 13/15 | 11/15 | 3/15 | 11/15 | 2/15 |
| e2_gimbal_apn | 13/15 | 10/15 | 3/15 | 12/15 | 3/15 |
| e2_gimbal_pn | 13/15 | 10/15 | 5/15 | 12/15 | 2/15 |

几个关键点：

- `retain / surge / climb` 在 gimbal 下已经接近饱和：14/15、11/15、12/15。
- `turns` 最好的是 gimbal + PN：5/15；world 下只有 1–2/15。
- `mixed` 仍然极难：world 下 0/15，gimbal 下 PD/PN/APN 为 2–3/15；纯追踪在 world 下为 4/15，但总体捕获时间与最小距离明显变差。
- shadow 的 `mixed` 也只有 1/15，说明混合目标的问题不只来自可见性，轨迹/制导本身也需要改。
- 纯追踪（PP）拿到的 23/75 主要来自 `mixed` 4/15，但它在 retain/surge/climb 上失去了 7 个 PD 成功的回合，且捕获时间从 10.72 s 变慢到 13.62 s，均值最小距离从 5.11 m 变差到 10.66 m。它不是全面的替代方案。

## 3. 配对比较

同一测试种子/同一初始条件下，逐回合配对：

| 对比 | 新模型 | 固定 | 新赢 | 新输 | 共同捕获 | 捕获时间配对中位数 |
|---|---:|---:|---:|---:|---:|---:|
| e1_pp vs e1_pd | 23 | 19 | 11 | 7 | 12 | +2.18 s |
| e1_pn vs e1_pd | 15 | 19 | 1 | 5 | 14 | 0.0 s |
| e1_apn vs e1_pd | 17 | 19 | 2 | 4 | 15 | 0.0 s |
| e1_terminal vs e1_pd | 15 | 19 | 0 | 4 | 15 | 0.0 s |
| e2_gimbal vs e2_world | 40 | 15 | 25 | 0 | 15 | 0.0 s |
| gimbal_pn vs gimbal_pd | 42 | 40 | 5 | 3 | 37 | 0.0 s |
| gimbal_apn vs gimbal_pd | 41 | 40 | 4 | 3 | 37 | 0.0 s |
| gimbal_terminal vs gimbal_pd | 40 | 40 | 2 | 2 | 38 | 0.0 s |

- **gimbal vs world 是唯一干净的大效应**：+25、-0 回合，且捕获时间没有变差；共同成功的 15 回合时间差中位数为 0。
- PP 的净增 +4 但赢 11 输 7，且所有共同成功回合平均/中位更慢；它是在改变成功集合，不是严格改进。
- PN/APN/terminal 的配对结果都没有显示稳定收益；gimbal 下 PN 的 +2 来自 5 赢 3 输，仍是小效应。
- gimbal 下 PD 与 PN 的共同成功回合计时中位差为 0；没有显著加速。

## 4. Shadow 诊断

- fixed（world）可见捕获 19/75；同一固定控制器在 shadow 下 43/75。
- 这 24 个额外回合是“目标已经/能够几何接近，但可见性判分失败”的直接证据。
- shadow 的 32 个失败标签是 `position`，不是 `visibility`；即即使去掉可见性约束，当前 PD 控制器仍然在 32 个回合里未能保持 1 m 球/位置包线。
- gimbal 下最佳 42/75，已接近 shadow 的 43/75：观测几何修复后，剩余的几何/制导上限约占 1–3 个回合；进一步收益应主要来自轨迹/制导和终端，而不是继续堆叠相机。
- shadow 使用的是真值目标状态和忽略可见性终止，不能当作视觉系统或实机成绩。

**注意：shadow 是当前 PD 控制器下的 FOV-free 诊断，不是任意控制器的绝对几何上界。** 例如纯追踪在 world 下 mixed 4/15，而 shadow-PD 的 mixed 只有 1/15。不同 guidance 的 FOV-free 性能可能不同。

## 5. E3：多训练种子 PPO

3 个训练种子，每个 75 回合测试；`capture` 为对应固定控制器，合并 225 回合：

| Variant | 模型 | 捕获 |
|---|---|---:|
| e3_ppo（gimbal + terminal + PPO） | fixed | 120/225 |
| | best | 119/225 |
| | last | 118/225 |
| e3_ppo_pd（gimbal + PD + PPO） | fixed | 120/225 |
| | best | 121/225 |
| | last | 122/225 |

- `e3_ppo`（terminal）8 次更新后没有收益，best/last 均低于固定。
- `e3_ppo_pd` 的 last 多 2 个回合（4 赢 2 输），但共同成功回合的捕获时间差中位数为 0；这不足以说明稳定的 RL 增益。
- 3 个训练种子差异很大：例如 `e3_ppo_pd` 的测试 last 分别为 39、41、42（满分 75），其中只有 seed 3003 达到 42；训练 seed 3001 的验证选模甚至选到了下降的 checkpoint。
- 验证选模表现不稳定：`e3_ppo_pd` seed 3001 的验证最佳 step 8，但测试 best 39 < fixed 40；seed 3002 验证最佳 step 0；seed 3003 验证没有捕获率提升，但测试 best/last 42。
- 这只能说明当前 8 次更新、当前动作/奖励下没有可复现增量；不能断定 RL 上限。当前建议仍不是直接扩大 PPO 轮数。

## 6. 失败与包线

- 全部非 shadow 失败是 `visibility`。
- 0 次超速、0 次倾角越界、0 次边界/速度失败。
- 峰值速度约 125 m/s（cap），峰值倾角约 59.6°（60° 银行限制附近）。
- 目前剩下的可见失败确实主要来自目标可见性/视锥/云台限制；但 shadow 的 32 个 `position` 失败表明，仅修 FOV 之后还会遇到几何接近与终端制导问题。
- `mixed` 是最难族；纯追踪能拿 4/15，但以高代价交换。`turns` 在 gimbal+PN 下 5/15，仍不高。
- 当前 `mean_visible_fraction` 在正常模式接近 1，原因是可见性丢失会终止回合；它不是“全程目标可见率”的无偏估计。shadow 的可见性分数才有诊断意义。

## 7. 结论

1. **Batch30 的核心假设被验证：观测几何/FOV 是 Batch29 的主要瓶颈。**
   - world 25.3% → gimbal 53–56%。
   - 配对 +25、-0；shadow 57.3%。
   - 当前 gimbal 已经基本恢复到 FOV-free 水平。

2. **在 FOV 修复之后，剩下的瓶颈是几何/制导，不是相机。**
   - 最佳 gimbal variant 56.0% 已接近 shadow 57.3%。
   - shadow 仍有 32/75 的 position 失败；`mixed` 仍只有 0–3/15。
   - 继续优化相机/云台的边际收益已经很小。

3. **当前 PN/APN/terminal 不构成稳定改进。**
   - world 下全部低于 PD；
   - gimbal 下 PN/APN 只有 +1–2 个回合；
   - PP 的 mixed 4/15 值得研究，但它净赢集合伴随大幅变慢和更多失败。

4. **8 次 PPO 仍无可复现增益。**
   - `e3_ppo` 变差；`e3_ppo_pd` +2/225，且无时间收益，随机种子间差异很大。
   - 不应在当前基线上直接扩大 PPO；应先做 guidance/terminal 和更稳定的强基线。

## 8. 建议的下一步实验

按优先级：

1. **补 gimbal + pure pursuit 的消融**（当前 B30 variants 没有 `e2_gimbal_pp`）：
   - PP 在 world 下 mixed 4/15，gimbal 可能把它转成更好的整体方案；
   - 同时报告捕获时间，避免只看捕获率。

2. **针对 `mixed / turns` 做制导专项**：
   - 3D PN/APN 的垂直通道、完整 terminal capture-angle/BPNG、目标加速度前馈；
   - 研究“PP 在 mixed 的优势”和 PD 在其他族的优势，做阶段切换/多策略选择，而不是单一全局 laws；
   - 对 target acceleration 估计做延迟/噪声消融。

3. **保留 gimbal 作为当前主线，但补真实云台模型**：
   - 舵机限速/限角、视觉延迟、丢帧、目标检测丢失、遮挡；
   - 如果实际硬件是固定机头相机，则应改为固定相机 + CBF/sector LOS 约束；
   - 理想 gimbal 的 56% 不能直接当作实机。

4. **RL 只在强基线上做**：
   - 先选定最佳 gimbal + guidance 组合；
   - 多训练种子、更多验证点、课程学习；
   - 当前 8 次更新、单一训练种子和 0 时间收益不支持扩大 PPO。

5. **模型与速度包线**：
   - 当前峰值倾角 59.6°、速度 125 m/s，包线已接近饱和；需要检查滚转/升力/速度限制是否是剩余 position 失败的一部分；
   - 下一步再谈高保真控制面和实机。

## 9. 结果文件

- `runs/b30_ablation/*/full/summary.csv`：75 回合的 variant 汇总。
- `runs/b30_ablation/*/full/episodes_*.csv`：每回合结果，含最终 `fov_margin_min`、`visible_fraction` 和 `shadow`。
- `runs/b30_ablation_e3_s*/e3_*/all/summary.csv`：3 个训练种子的 PPO 汇总。
- `runs/b30_ablation_e3_s*/e3_*/all/training/selection.csv`：验证选模记录。
- `runs/b30_ablation_e3_s*/e3_*/all/batch30_lite.zip`：打包结果。

本报告只汇总已有运行，不改变 B30 代码/配置。
