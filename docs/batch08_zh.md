# Batch08 跨任务复习和组合泛化

本批次测试在相同 PPO 采样预算下，分配部分环境复习定点任务能否改善 R11 保留，同时保持 F4、F5 的持续跟拍。沿用 Batch07 的理想稳定相机、已知尺寸、低速轨迹、2 m 固定世界方向偏移。仅限仿真，未接入实拍检测器。先读 [Batch07 定义](batch07_zh.md)。

## 启动

Python 3.10+、NumPy、PyTorch。只画图时还需 matplotlib。项目根目录运行。Batch08 对 Batch07 增加可选回调，对定点评估新增 R19。旧版 Batch07 未完成的任务须用原提交 8dbd447 的独立工作目录续跑，原有摘要检查会拒绝代码变化。

```bash
python -m unittest discover -s tests -p test_batch08.py
python -m scripts.audit_batch08 batch07_results.zip --out runs/audit08 --plots
python -u -m scripts.run_batch08 --device cuda --init feedback --smoke --out runs/b08_smoke
```

离线复算是可选的，不依赖训练。它只读取 Batch07 每个测试种子保存的第一条轨迹。sampled_summary.csv 不代表整批回合。图片选训练种子 701、测试种子 117001，比较参考机位与实际机位。

正式运行用 Batch07 相同的预训练权重，启动前确认 sha256 为 5caf4c36bc2da3541a2e8cef4bd2ef8be622f16f032917f089dca13b8d93e1a8。缺少该权重可用 --init feedback 固定反馈初始化，需单独报告。

```bash
INIT=runs/feedback71/best_L2.pt
sha256sum "$INIT"
python -u -m scripts.run_batch08 --init "$INIT" --device cuda --out runs/b08 --plan
python -u -m scripts.run_batch08 --init "$INIT" --device cuda --out runs/b08
```

快速首轮可另加 --orders mixed --seeds 801 并换目录。断点续训在同命令后追加 --resume。每次 PPO 更新保存 latest.pt，每个场景和测试种子缓存五个检查点评估。进度计数按更新和场景组数，耗时并非等长。恢复时核验代码摘要、初值和实验参数。每个训练种子完成后更新根目录汇总。另开新目录可用 --hold-pct 0 25 50 测剂量效应。可用 --orders mixed reverse serial replay 扩展对照，replay 只改变跟拍子批的历史抽样。

## H01–H08 设计

- H01、H02 位置容差 20/25/30/35/40 cm × 时间占比 80/85/90/95/100%。每种容差还统计最长连续未达标秒数的回合均值。保留前 5 秒恢复、画面中心偏差小于 0.1、全程无退出。退出后剩余帧全部计失败。30 cm 与 90% 是预先确定的主判据，运行时自动与原评价器比对。
- H03、H04 两种课程 × 两种定点占比。mixed 跟拍四项均匀抽样，reverse 按 F3、F2、F1、F0 顺序专项学习。0 组仅跟拍，25 组每次更新用 192 个跟拍环境与 64 个定点环境，后者均匀抽取 R00、R01、R03、R09 对应训练分布。所有环境使用同一个当前策略重新采样、同一次归一化和 PPO 更新。未提供任务 ID。各组总样本量相同，25 组跟拍样本少 25%，解释结果时须考虑此差异。跟拍和定点损失没有额外配平。
- H05 配对的 2×2 设计。R19 保留综合背景和短时阵风，去除恒定与时间相关随机项。R09 只加恒定项，R18 只加随机项，R11 两项都加。交互量为 100 × [(R11−R09)−(R18−R19)]，单位百分点。负值表示达标时间损失大于两个单项损失之和。这个量也受指标饱和影响，不能单凭它断定动力学机制。
- H06 默认训练种子 801–803，测试 128001–128003，每种子 64 个环境，每回合 30 秒。每个检查点评估 13 个条件。共 12 次训练，每次 4 阶段 × 15 次更新 × 256 环境 × 300 步。F4/F5 与 R11 均不进训练。它们已用于前期分析，结论限于新种子复现，不代表全新轨迹族。
- H07 在 F4 同一场景中仅对策略输入的检测框宽高乘 0.9 或 1.1，保留真实几何、居中判定和退出逻辑。该消融只衡量框尺寸偏差，不含漏检、相机旋转和重捕获。
- H08 提供 Batch07 轨迹离线绘图。Batch08 各组每个视觉场景保留末阶段第一条轨迹，F4_small 和 F4_large 目录下的轨迹列为真实投影，模型读取缩放后的宽高。时间为从 1 开始的行号除以 50。

## 如何读结果

1. summary.csv 按训练种子统计均值和样本标准差，retention.csv 保存每个种子的 stage0–4 达标时间占比、首末变化 gain_pp 和历史峰值减最终 drop_from_peak_pp。score 和 success 均为 0 至 1 的比例，后缀 pp 为百分点。R 类 success 按末秒，F 类 success 按整个回合。
2. paired.csv 用同一顺序、同一训练种子的 0 组作参照。先检查 R11 的 stage4_delta_pp 和 final_exit_delta_pp，再检查 F4/F5。建议预先把 F4 和 F5 各自最多下降 2 个百分点作为探索性容忍范围，同时要求 R11 改善且退出率不增加。若 F4 成功率仍为零，应报告未通过原标准。三种子只做初筛，分别展示所有配对差值。
3. interaction.csv 记录每个种子各阶段的 H05 结果。子目录 cross_eval.csv 是全量测试的分组指标，thresholds.csv 包含全部回合聚合后的阈值扫描。每个模型只保留代表轨迹，不能从单条轨迹推断总体。保留 stage0.pt 到 stage4.pt 可重新评估。
4. 不以留出集挑选阶段，统一报告 Stage4。定点与跟拍共用权重，出现退化时还需要区分任务冲突与遗忘。若兼顾两者的方案没有出现，先报告权衡。
