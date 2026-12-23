# Batch24 · 速度预测的独立验证

Batch23 正式实验每组 5120 回合，三个方案均完成全部 300 秒任务。F7-start、fixed65 和 preview 超速回合分别为 572、46 和 0。最长连续超速为 0.78、0.22 和 0 秒。preview 相比 F7-start 的配对到位时间差中位数为 +0.16 秒。100 和 120 米的两种观测条件共享轨迹，回合并非全部独立。这些结果仅适用于当前仿真。

Batch24 冻结原版和 preview，新增 reactive，对 preview 仅将预测时间从 0.4 秒改为零。沿用 8 m/s 超速记录、连续 50 帧或单帧超过 9 m/s 终止。保留严格评分。无需启动 Blocks，不训练 PPO。

在当前工作树使用 airsim 环境执行

```bash
bash batch24.sh pilot
bash batch24.sh all
```

pilot 使用旧种子检查接口，30 秒窗口，每组 40 次均成功，原版、reactive、preview 分别有 4、1、0 次超速。all 顺序运行 holdout 和 stress，也可按名称单独运行。两组均用新种子 423101 至 423104，每组 15360 个回合，接近预算 240 秒，跟拍 120 和 300 秒。stress 将横向风波形倍率从 4 提高至 8，实际风速随时间变化。按相同命令续跑，已完成种子跳过。代码变化后用 --out 指定新结果路径。

查看 runs/b24/{holdout,stress}/paired.csv 及 batch24_lite.zip。优先比较 preview 相对 reactive 避免和新增的超速回合 avoided、new_over，同时检查 300 秒成功数、峰值速度、共同到位样本的配对时间差和各自成功回合的平均 RMSE。preview 两行使用不同参考组，不要重复累加。结合 summary.csv 和 families.csv 查看最远距离及轨迹族。新种子结果仅用于验证，不据此调参后重复宣称独立验证。
