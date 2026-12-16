# Batch05 · 定点悬停诊断与独立连续控制对照

A、B 使用单机定点仿真。C、D、E 使用 Gymnasium 的 Pendulum-v1，观测、动作与飞行模块独立。后者用于筛查算法与优化器，不能直接得出悬停性能排名。原有脚本默认行为保留。

## 准备和运行

建议使用独立 Python 3.10–3.12 环境，先准备与本机匹配的 PyTorch 2.3+。测试环境为 Python 3.12、PyTorch 2.15 CPU。安装前可先检查 pip 的解析结果，避免替换已有 CUDA 环境。

```bash
python -m pip install -r requirements-batch05.txt
python -m unittest discover -s tests -p test_batch05.py -v
python -m scripts.run_batch05 --stages all --plan --out runs/b05
python -u -m scripts.run_batch05 --stages all --smoke --device cuda --out runs/b05_smoke
```

A 从 runs 加载 scratch71、feedback71 的 best_L2.pt，b03_train 中 transfer_scratch_101、transfer_feedback_102、transfer_feedback_103 的 best.pt，以及 b04 中 201–203 的全部入选模型（P5.pt 位于 P0 文件夹）。B 仅需 runs/feedback71/best_L2.pt。目录可用 --weights 替换。只加载可信权重和自己的恢复目录。CDE 不需要旧权重。

### 推荐分批执行

```bash
python -u -m scripts.run_batch05 --stages A --device cuda --out runs/b05_a
python -m scripts.plot_batch05 runs/b05_a

python -u -m scripts.run_batch05 --stages B --device cuda --seeds 398 --updates 6 --out runs/b05_pilot
python -u -m scripts.run_batch05 --stages B --device cuda --out runs/b05_b
python -m scripts.plot_batch05 runs/b05_b

python -u -m scripts.run_batch05 --stages CD --out runs/b05_cd
python -m scripts.plot_batch05 runs/b05_cd

python -u -m scripts.run_batch05 --stages E --finalists PPO_Adam SAC_Adam --out runs/b05_e
python -m scripts.plot_batch05 runs/b05_e
```

根据 C、D 的验证曲线预先确定 E 的两组候选。上面使用预设组合。E 的五个训练种子和最终测试初态与 C、D 分离。若只做一次全流程，可以用以下命令替代上述分步正式任务。all 不自动挑选赢家。

```bash
set -o pipefail
python -u -m scripts.run_batch05 --stages all --device cuda --out runs/b05 2>&1 | tee b05.log
python -m scripts.plot_batch05 runs/b05
```

新实验用新目录。中断时原命令追加 --resume，核对配置、版本及权重哈希。A 若未完成会重做整组。B 每次更新保存，评估中断则重做该模型的评估。CDE 按块保存模型和必要的经验池，跳过已完成任务。ETA 是按进度单位平均的粗估，跨阶段及刚恢复时误差较大。每个任务使用独立目录，不要并发写同一个输出目录。smoke 仅验证接口，A、B 中的短回合不代表真实表现。

## A · 哪个条件导致末秒未稳定

完整 A 评估 23 个模型，R03、R00、R01、R02、R09 各 3 个评估种子 96001–96003，每批 128 个样本，时长 10 秒。R03 优先执行。末尾窗口为 1、10、25、50、100、250、500 帧。保留原来的连续 50 帧标准。全程窗口包含初始恢复过程。

- stability_breakdown.csv 分别列出位置、速度、姿态代理量通过率，所有通过率都要求未越界。stable_n 与各项互斥失败计数之和应等于 n。
- episode_codes.csv 按样本记录，0 为通过，1 为位置 p，2 为速度 v，4 为姿态 r，按位相加表示同时违反。8 表示全程发生过越界，优先级最高。速度未达标与速度越界是不同事件。
- window_sensitivity.csv 统计每种评价窗口。failure_overlap.csv 按相同初始样本配对，delta_stable 为右侧减左侧。audit_metrics.csv 保留原 Batch04 指标。
- [CPU 实测 R03 计数](batch05_R03_cpu.csv) 中 feedback71 的 384 条样本有 261 条稳定、122 条仅速度未稳定、1 条仅位置未稳定。设备差异会改变随机样本，复核 CUDA 结果请在原环境重跑。

## B · 定点任务训练分布

同一 feedback71 初始化，使用原 PPO 和原奖励。每轮 256 环境 × 300 步，60 轮，训练种子 301、302、303。共 18 次训练、82,944,000 个新增决策步。训练过程中使用固定预算末轮策略，未使用测试数据选模。

|组|训练分布|
|---|---|
|B00|复现原 20% 基础、40% 恒定、40% 联合|
|B01|仅恒定扰动|
|B02|仅时间相关随机扰动|
|B03|基础、恒定、时间相关随机、联合各 25%|
|B04|三个等长阶段，基础 → 恒定与随机各半 → B03|
|B05|沿用 B03，随机扰动的创新项幅度减半，测试保持原幅度|

每次重置按上述概率抽样。末轮独立测试使用 99001–99003，每个 128 样本，10 秒。R03 为主指标，R00 和 R01 检查退化，R02、R09 检查迁移。B04 同时改变暴露比例与次序，不能单独归因于次序。B05 仅测试随机项幅度外推。distribution_summary.csv 为逐训练、评估种子结果。各子目录 train.csv 和 latest.pt 用于查看训练曲线和恢复。

## C、D、E · Pendulum-v1

C 比较 PPO_Adam、LSTM_Adam（RecurrentPPO）、SAC_Adam、TD3_Adam。D 固定 PPO，比较 Adam、AdamW、RMSprop、带动量 SGD。同一学习率 0.0003，未经每种优化器单独调参。C、D 的 PPO_Adam 是重复对照，不作为新增独立证据。E 默认 PPO_Adam 对 SAC_Adam，可用 --finalists 指定两种不同组合。

每次 20 块，每块 2000 交互步，共 40000 步。C、D 各 12 次，E 10 次。可用 --blocks 调整。均在 CPU 运行，即使 A、B 指定 CUDA。以完整回合边界重建采样，按块固定随机流。SAC、TD3 使用经验池，TD3 使用动作噪声。固定预算比较的是整套实现的效果，包含采样与更新比例差异。

- algorithm_compare.csv、optimizer_compare.csv、confirmation.csv 报告末轮独立测试回报，越大越好。正式评估每次 20 个回合。
- sample_efficiency.csv 保存各块验证结果。walltime_efficiency.csv 以最短完整训练时长为预算，使用此前最后一个完整块；若未完成首块则 available=False。计时仅包含 learn，排除验证、存盘和环境初始化。计时比较应避免并行抢占 CPU。
- gradient_statistics.csv 记录优化器更新前梯度范数和最后一批日志。PPO 已执行梯度裁剪，离策略算法合并 Actor 与 Critic 优化器更新；不同算法范数不能直接横比。不适用的字段留空。
- B–E 各目录 confidence_intervals.csv 先对同一训练种子下的评估求均值，再按独立训练种子计算均值、标准差、四分位数、极值与双侧 Student t 95% 区间。paired_delta 为当前组减该阶段第一组。同一固定来源的迁移重复不能代替多预训练来源。仅 3 个种子时区间属探索性统计，单种子不报告区间。图表在各子目录 overview.png。
