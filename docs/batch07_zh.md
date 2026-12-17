# Batch07 扰动泛化、专项知识保留与低速跟拍

使用 Python 3.10+、NumPy 和支持 CUDA 的 PyTorch，在项目根目录运行。只用单机仿真，无需 AirSim、检测网络或 Pendulum。先验证可运行性，再提交整批训练。此版本也包含 Batch06 的 scripts.run_b06_hold，不需要再打补丁。

## 运行

```bash
python -c 'import torch; print(torch.__version__,torch.cuda.is_available())'
python -m unittest discover -s tests -p test_batch07.py
for task in hold follow; do
  python -u -m scripts.run_batch07 --task "$task" --init feedback --arms replay --smoke --device cuda --out "runs/check07_$task" || break
done
```

正式实验优先用同一份 Batch02 feedback71 权重。权重不在仓库，实际目录不同可改 INIT。若只有 Batch05 的 B 权重，可指向同一份 b05_b/B/B00_301/latest.pt，但要单独报告初始化来源。也可将 INIT 设为 feedback，这会固定使用 seed 71 的反馈初始化和未训练网络，不能与预训练权重的结果混合。

```bash
INIT=runs/feedback71/best_L2.pt
python -u -m scripts.run_batch07 --task hold --device cuda --init "$INIT" --out runs/b07_hold
python -u -m scripts.run_batch07 --task follow --device cuda --init "$INIT" --out runs/b07_follow
```

两条命令相互独立。建议先用同一初值比较。需要测试定点训练迁移时另开目录，避免用测试结果选起点。以下命令预先固定 replay_701 的最终权重。

```bash
python -u -m scripts.run_batch07 --task follow --device cuda --init runs/b07_hold/replay_701/stage4.pt --out runs/b07_transfer
```

加 --plan 只看预算。加 --arms serial replay --seeds 701 可先做两组小试，换输出目录。每个任务默认 4 种策略 × 3 训练种子 701–703 × 4 阶段 × 15 更新，每更新 256 个环境 × 300 步，4 个 PPO epoch。每模型共 4608000 次决策。--envs 与 --updates 可调，变更并行数会改变采样预算。训练 6 秒一段，正式评估 30 秒，控制 50 Hz，积分 1 kHz，测试种子 117001–117003 各 64 个并行样本。进度单位分别是一次更新和一组检查点评估，耗时不同。冒烟只检查接口，不能报告成绩。

中断后原命令追加 --resume。每次更新原子保存模型与优化器，按更新编号重建采样流，保留各测试组缓存。会检查配置、起点与主要脚本摘要。新实验使用不同目录，避免多进程共写。代码变化后另建目录。

## 研究设计

|组|课程抽样|
|---|---|
|serial|四个专项依次训练|
|reverse|相同专项逆序训练|
|replay|首阶段纯专项，此后每次重置以 75% 概率选当前专项，25% 均匀重练以前专项，重新采样当前策略轨迹|
|mixed|每个阶段均匀混合四项|

保持总环境步数一致，专项暴露次数会不同。stage0 为初值，stage1–4 为各阶段末尾。每次训练完成后，对五个权重用相同初态和测试种子重测所有任务，不使用测试分数选权重。未见任务仅指本次课程未采样，须核对上游预训练经历。

### 定点

依次为 R00 普通、R01 恒定、R03 时间相关随机、R09 综合。保留 R02 周期和 R04–08 观测噪声、延迟、参数变化及组合测试。R11 在 R09 同向叠加独立随机过程，R12 每 6 秒切换普通、恒定、随机、延迟噪声加恒定和阵风、恢复，无重置。R12 使用普通初态和参数。

以 R11 为基准，R09 去随机项，R13 去延迟，R14 去噪声，R15 去阵风，R16 回到普通动力学分布，R17 回到普通初态，R18 去恒定项。相同随机流，比较移除因素后的分数变化。因素会相互作用，差值不能简单相加。

定点 score 为第 5 秒后存活且位置误差 <10 cm、姿态代理量 <0.087 的帧比例。success 为末秒全部达到上述标准，strict 另要求该秒速度 <0.10 m/s。始终保留硬退出。要看 R12 每段末秒和多速度门槛，使用 Batch06 入口和原 B 权重。

### 跟拍

低速虚拟目标，固定世界 +X 方向的稳定相机，画幅归一化，焦距与对应画幅之比均为 0.5，正对相机的 0.30 m 方形目标，期望保持在目标世界 X 轴负方向 2 m 处。该偏移不随航向旋转。检测框为归一化 cx,cy,w,h。使用已知尺寸和理想投影估算相对偏差，配合自身速度、姿态代理、角速率和推力组成 13 维输入，原策略输出四维 CTBR。无目标真值速度输入。训练奖励使用真实误差和相对速度。理想几何会几乎精确恢复位置，未验证未知尺度、相机转动、漏检或实际图像。

F0 静止构图，F1 直线，F2 正弦横移，F3 圆周。F4 留出三维八字，F5 同一八字叠加随机侧向扰动。103、111 为原始状态观测下的 R03、R11 定点回测，只量化原任务保留。F4 相对 F5 的差值反映侧扰影响。

跟拍 score 是第 5 秒后同时满足存活、三维构图参考点误差 <0.30 m、归一化画面中心偏差模长 <0.10 的时间比例。完整回合 success 要求无退出且 score 至少 90%。检测框不全可见、距离小于 1 m 或触碰原有硬边界立即失败，不重捕获。退出后的帧按不合格计算。error_m 仅统计存活帧，应同时检查 exit、lost、near。center 为全程存活且居中的帧占比。上述数值是仿真实验约定。

## 结果读取

- summary.csv 按组别、任务输出各训练种子均值与样本标准差。先看 R11、F4、F5 的 stage4、success 和 exit，再看旧任务保留。只有 3 个训练种子，避免把并行回合视为独立训练重复。
- retention.csv 每个训练种子一行一个任务，stage0–4 对应 score。gain_pp 是最终减初始，backward_pp 是最终减首次完成该专项后的得分，forgetting_pp 是学过后的历史最高减最终。单位为百分点。最后一项、混合组和留出任务没有独立的后续遗忘定义，留空。vs_full_pp 是逐项移除后的最终分数减完整场景分数。
- 子目录有 train.csv、cross_eval.csv、latest.pt、stage0.pt 至 stage4.pt。F 开头的 CSV 是最后检查点第一个样本的实际位置、参考位置、框和终止标志，时间为行号从 1 开始乘 0.02 秒。参考位置加 (2,0,0) 即目标中心。
- 建议按训练种子配对比较 replay 与 serial 的旧任务遗忘、留出分数和退出率，reverse 检查顺序效应，mixed 检查持续覆盖全部任务的效果。若要用本轮测试调参，另留新种子做确认。
