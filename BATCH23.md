# Batch23 · 接近阶段的速度控制

## Batch22 结论

历史策略复测已生成 15,360 条跨后端配对记录。每个控制器 5,120 条，包含 100、120 m 两种观测条件下重复的运动轨迹，不能视作相互独立的样本。以到位后 300 秒成功为主指标。

| 方案 | 成功数 | 超速 | 超时 |
|---|---:|---:|---:|
| Torch F7-start | 5032 | 0 | 88 |
| AirLib F7-start | 4548 | 572 | 0 |
| AirLib 复测 Batch21 last | 4605 | 515 | 0 |
| AirLib Batch22 best（56） | 4527 | 593 | 0 |
| AirLib Batch22 last（96） | 4554 | 566 | 0 |

F7-start 由 Torch 切到 AirLib 后，74 次原超时转为成功，14 次原超时转为超速，558 次原成功转为超速。572 次超速均在确认到位之前，395 次发生在前 5 秒。crossover 与 stopgo 分别占 208 和 200 次。峰值记录截至首次越界，无法据此推断继续飞行的最大速度。两套后端同时改变了多项参数，结果不能单独归因于阻力或推重比。

## 双评分

以 50 Hz 采样三维速度。主指标允许短时超过 8 m/s，连续 50 帧超出或单帧超过 9 m/s 才因速度终止。回到 8 m/s 及以下即清零连续计数。其他终止条件不变。两阈值为实验设定，见 batch23.py 的 soft_speed。同步按旧规则独立计分，逐回合 strict_failure 和 strict_success_* 用于复核。over_s 和 max_over_s 分别为有效评分期间累计和最长连续超速秒数。paired.csv 的 rescued 为旧规则速度失败且新规则最终成功的回合数。重复短时超速只计入统计，不另扣分。

## 实验方案

在相同 AirLib 引擎和同一批轨迹上比较三种固定控制器，关闭 PPO 残差，保留动作延迟，同时记录新旧速度判据。代码在 batch23.py、follow/control.py。preview 使用本机速度、推力与滤波负载估计的沿速度方向加速度，不读取目标未来轨迹。预测速度等于当前速度加 0.4 秒乘以限制在 0 到 6 m/s² 的加速度。超过 7.15 m/s 的部分乘以 2，从 7 m/s 参考预算中扣除，最低为 5 m/s。该方法不保证绝对限速。

新版 pilot 下 F7-start 40/40，4 次短时超速均恢复，最长 0.42 秒，峰值 8.2475 m/s。另两组成功数不变。下表仅为原严格版历史数据。

| 方案 | pilot 成功 | 超速 | 超时 | 共同到位样本的时间差中位数 |
|---|---:|---:|---:|---:|
| F7-start | 36/40 | 4 | 0 | 0 |
| fixed65 恒定 6.5 m/s 参考预算 | 39/40 | 0 | 1 | +5.12 s |
| preview 动态参考预算 | 40/40 | 0 | 0 | +0.10 s |

pilot 仅用一个种子、60 和 250 m、150 秒接近和 30 秒跟拍。正式 full 保留 Batch22 的 4 个种子、240 秒接近和 120/300 秒跟拍，holdout 使用新种子 423101–423104。每组 15,360 回合。比较 300 秒成功率、超速与超时、相对 F7 的胜负、共同到位的时间差和各轨迹族结果，特别检查 250 m。先在 full 检查基线与 Batch22 一致，再冻结参数运行 holdout。不要用 holdout 反复调参。

## 服务器运行

```bash
cd /media/kaneki/5490675f-8f6a-4932-bae3-f457edde3ca0/wujiaqi/UAV_RF/code-b23-soft
source ~/miniconda3/etc/profile.d/conda.sh
conda activate airsim
bash batch23.sh full
# 固定参数后，在新种子上验证
bash batch23.sh holdout
```

结果分别位于 runs/b23_soft/full 和 runs/b23_soft/holdout。paired.csv 按控制器和轨迹族汇总，summary.csv 按距离和观测条件汇总，families.csv 细分到起步方式，episodes_*.csv 为原始回合。batch23_lite.zip 包含清单和表格。中断后重跑同一命令，已完成的种子跳过。改动代码后用 --out runs/b23_v2 指定新目录。无需 Blocks。此批不训练新权重。
