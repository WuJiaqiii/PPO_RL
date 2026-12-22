# Batch17 · 单目持续跟随的速度与距离误差

本批次把起步瞬态、提速响应、稳态间距和学习退化分开检验。沿用 1 kHz 动力学、50 Hz CTBR、10 m 期望间距、原有安全终止与 Batch16 主任务。配置 [b17.yaml](../configs/ablation/b17.yaml) 继承 b16.yaml。主任务 Actor 仅使用当前或过去的检测框几何和自身状态。仿真目标运动、未来速度安排、奖励和 Critic 的专用量不会作为 Actor 输入。基础课程 C01/C02 沿用旧位置保持接口。

## 快速开始

在仓库根目录和已有 PyTorch 环境中执行。默认 DEVICE=cuda，CPU 可在命令前加 DEVICE=cpu。通过 OUT 指定输出根目录，默认 runs/b17。

```bash
conda activate airsim
bash run_batch17.sh plan
bash run_batch17.sh all --smoke
bash run_batch17.sh control --arms A0 A1 A3 A7 --suites primary ramp --trace
```

control 单独检验初始化控制，不训练，不需要任何历史权重。省略 --arms 将评估 A0～A7。先比较 A3-init 与 A7-init 在 starts.csv 中的 rest 和 matched，再在 scenes.csv 按速度看末段偏差和倾斜失败数。A6-init 的空反馈仅用于负对照。

如已保留旧模型，可在同一 OUT 下补充冻结评估。默认使用 runs/b14/seed_901/F4/best.pt，--b14 指向包含 seed_901 的目录。B16-M01 读取 runs/b16/full/train/1601/M01/best.pt。缺少该文件时从命令中去掉 B16-M01。--b16、--seed14、--seed16 可覆盖路径和种子。

```bash
bash run_batch17.sh frozen --frozen B14-F4 B16-M01 --suites primary ramp
bash run_batch17.sh all --pilot --arms A7 B5 C6
```

smoke 为接口检查，评估仅 10 步。pilot 每组 6 轮共 38,400 步，评估仅 6 秒。两者结果只供调试，输出位于独立的 smoke、pilot 目录。正式实验使用 full。

## 正式训练

优先运行同一初始化的免训练与训练后对照。以下是一个分段运行方案。可跳过首条直接跑全部。请顺序执行，避免同一目录多个进程写入。

```bash
bash run_batch17.sh all --arms A0 A3 A7 --suites primary ramp
mkdir -p runs
nohup bash run_batch17.sh all --groups A B C D --suites primary ramp > runs/b17.log 2>&1 &
tail -f runs/b17.log
```

all 包含选定分支的训练和 best/last 评估，独立控制与冻结模型用 control 和 frozen。默认只评估 primary。共 24 个独立训练分支，默认种子 1701。每组 40 轮 × 256 环境 × 300 步，合计 73,728,000 次环境交互。--groups 与 --arms 二选一。也可分开运行 train 和 eval。

- 同一命令重启会恢复上次完整训练轮和已写评估块。训练中断后直接重跑即可。train.csv 每轮刷新。数据、开发与留出场景、代码、设备及各评估权重均校验。代码、设备或配置改变后请换 OUT。
- 新模型均从头训练。A0 = B0 = C1 = D0，共用一个目录。默认使用单帧 13 维观测、可训练线性反馈、零输出残差的 Tanh MLP、PPO 和 K1 式 29 维仿真状态 Critic。C1 的 Actor 与 Batch16 的三帧 K1 不同。
- 训练采用三阶段 10/15/15 轮，约 30% 历史课程。C4 在相同总交互预算内先用 20 轮训练 C01～C08，再用 5/7/8 轮训练三阶段大场景。此项比较课程排序与预算分配，不完整复刻 B14 的训练轮数或保护项。

| 组别 | 分支及改动 |
|---|---|
| A0 / A1 / A2 | 原反馈 / 水平观测误差限幅放宽至 2 倍 / 水平速度阻尼输入减半 |
| A3 / A7 | 估计相对速度反馈 / 在 A3 上从自身速度初始化参考速度，并将其变化率限制为 1.5 m/s² |
| A4 / A5 / A6 | 有界水平误差积分 / 名义二次阻力引起的姿态补偿 / 禁用线性反馈，仅训练网络 |
| B1 / B2 / B3 | 当前、40 ms、100 ms 三帧与掩码 / 框几何后向差分 / 一阶低通后的差分 |
| B4 / B5 | 对数视觉尺度变化率与有效标志 / 六帧 100 ms 滑窗 GRU，训练时重算窗内梯度 |
| C0 / C1 | 标准 PPO 当前观测 Critic / 改用仿真状态 Critic |
| C2 / C3 / C4 | 在 C1 上单独将 Actor 学习率乘 3 / 每轮 PPO 更新从 2 增至 4 遍 / 恢复分阶段专项课程 |
| S0 / C5 / C6 | 单帧 SAC 双 Q 基线 / 每两次 Q 更新才更新 Actor 和温度一次 / 独立测试退化回滚 |
| D1 / D2 / D3 / D4 | 在 D0 上单独增加相对速度平方损失 / 每步绝对间距偏差损失 / 构图损失 / 用动作差分替换动作幅度惩罚 |

A3 从未限幅的可测框几何误差差分推算目标水平速度，差分截断后用 0.15 s 时间常数低通，再计算自身相对速度。A7 仅限制进入反馈的估计参考速度，保留原飞行器速度上限和姿态约束。积分、时序窗、滤波与动作历史在各环境独立重置。D 组仅改大场景训练奖励，依据外部指标比较。S0、C5、C6 共用原 SAC 回放和目标网络设置。

## 选模、复验与输出

独立种子 370011 用于选模，45 s 回合、10 s 预热，每两轮和阶段结束验证。按完成率、达标占比、较低惩罚后平均绝对位置误差依次比较。早退余帧按 130 m 计入该误差。保留第 0 轮与 last，避免零达标时丢失连续误差改善。C6 若较历史最佳完成率下降超过 5 个百分点或达标占比下降超过 10 个百分点，恢复最佳完整训练状态（含双 Q、目标网络、优化器、温度和回放缓存），并将 Actor 学习率按累计回滚次数减半，最低为初始值的 1/8。课程轮次与交互预算继续前进。日志的验证值记录回滚前的候选，last 是回滚后的有效策略。

```bash
bash run_batch17.sh eval --arms A0 A3 A7 --suites scan drag screen scale B D long history --checkpoints best
bash run_batch17.sh compare
# 确定候选后用新的训练种子和独立留出集
bash run_batch17.sh train --arms A0 A7 --seeds 1702 1703 1704
bash run_batch17.sh eval --arms A0 A7 --seeds 1702 1703 1704 --heldout --suites primary ramp history
```

- primary 使用直线和综合轨迹、2～3 m/s 五档速度、静止与同速起步。默认每种场景 3 个评估种子 × 8 回合。180 s 去掉前 40 s 后，位置误差 <3 m 且归一化中心误差 <0.1 的帧计为达标。提前终止后余帧记零。完整且达标占比至少 90% 计成功。
- ramp 从 2 m/s 直线开始，第 60 秒起用 5 秒线性提速到 2.5、3、3.5、4 m/s。responded 统计提速结束后曾连续 1 s 前向速度误差不超过 0.2 m/s 的回合占比。response_s 是这些回合从提速结束到首次满足该条件的窗口起点。peak_lag_m 为完整回合从开始提速至结束的最大正距离偏差。必须同时检查完成率和末段偏差。
- scan、drag、screen、scale、B、D、long 沿用 Batch16 的场景网格。history 运行 C01～C08 课程保留测试，使用各课容差。长时评估可只跑入围模型。
- overall.csv、starts.csv、scenes.csv、paired.csv 分别按模型、起步条件、场景、同键配对汇总。优先查看 success、complete、score、tail_bias_m、tail_slope_mps、clip、n_tilt、n_heading。RMSE 仅统计有效帧，末段偏差只统计完整回合。配对需评估种子、场景和槽位完全相同，差值为模型减基线。--trace 为每个场景首个槽位输出 5 Hz NPZ，包含位置、参考点、速度、动作、姿态判据和 live 掩码。
- 结果压缩可在仓库根目录执行，默认跳过模型和回放缓存。

```bash
find runs/b17/full -type f \( -name '*.csv' -o -name '*.json' -o -name '*.npz' \) -print | zip -@ b17_results.zip
```
