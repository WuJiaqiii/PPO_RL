# Batch16 P0 · 单目检测框持续跟随

目标是在同一套 1 kHz 动力学、50 Hz CTBR、10 m 参考间距和原有奖励下，判断跟随退化与起步、稳态误差、学习算法、控制网络或信息权限的关系。Actor 使用检测框推导的几何特征和自身状态。无需训练检测器。默认在仓库根目录使用已有 PyTorch CUDA 环境，配置见 [b16.yaml](../configs/ablation/b16.yaml)。

## 初次运行

```bash
conda activate airsim
bash run_batch16.sh plan
bash run_batch16.sh all --smoke
bash run_batch16.sh all --pilot --arms H2 K3 --suites primary
```

- 默认 DEVICE=cuda，CPU 自检可用 `DEVICE=cpu bash run_batch16.sh all --smoke`。smoke 缩短到 10 个评估步，部分场景仅取 3 例。pilot 每分支训练 6 轮共 38,400 步，主评估仅 6 s。两者只用于排错，不能据此选模。
- 默认分别写入 runs/b16/smoke、pilot、full。可通过 OUT 指定共同根目录。重跑原命令会恢复最近完整训练轮、跳过已完成评估块。修改设备、代码或配置后请选择新的 OUT。不要同时向相同目录运行多个写作业。
- 正式初筛使用训练种子 1601。每分支 40 轮 × 256 环境 × 300 步，合计 3,072,000 步。三阶段各 10、15、15 轮，约 30% 环境回放旧课程。十组共 30,720,000 步。每组都从相同反馈初始化、零残差输出起步，无旧权重依赖。

先跑四组主对照，或直接执行下面第二条任务跑全组。第一条完成后第二条会复用其结果。

```bash
bash run_batch16.sh all --arms M00 M01 M10 M11
mkdir -p runs
nohup bash run_batch16.sh all > runs/b16.log 2>&1 &
tail -f runs/b16.log
```

all 依次训练各分支并评估 best 与 last，默认使用 primary、screen 开发场景。也可分开使用 train 和 eval。每 5 轮和阶段结束用 30 s 的独立短验证任务选模，允许初始反馈胜出。若 best_step=0，务必对照 last 查明策略更新的影响。

## 消融对照

| ID | Actor | 算法及 Critic |
|---|---|---|
| M00 / M01 | 单帧，Tanh MLP | PPO V(o) / SAC 双 Q(o,a) |
| M10 / M11 | 单帧，ELU 与 LayerNorm | PPO V(o) / SAC 双 Q(o,a) |
| H0 即 K0 | 三帧，ELU 与 LayerNorm | PPO V(o) |
| H1 / H2 | 同 H0 | SAC 双 Q(h,a) / 双 Q(h,相对运动量,a) |
| K1 / K2 / K3 | 同 H0 | PPO V(s) / V(h) / V(h,s) |

- o 为当前 13 维可测量。历史 Actor 读取当前、前 40 ms、前 100 ms 的观测与有效标记，共 41 维。h 再加过去 5 次动作，共 61 维。s 是 29 维仿真状态近似。相对运动量为参考相对位置及后向差分速度、加速度。特权信息仅进入训练用价值网络。K0 与 H0 共用同一训练目录。
- M 组提取算法、结构与交互效应。H0 对 M10 检验 Actor 历史，K2 对 H1 比较相同历史信息下的 PPO 与 SAC，H2 对 H1 检验训练专用信息。H0 对 H1 还包含 Critic 信息差异。
- M10/M11 适配 SimpleFlight 的网络设计，H2 借鉴 D-VAT 的非对称 SAC。原论文未来轨迹输入、RGB 观测和训练管线未引入主对照。P1/P2 的已知参考、反馈移除、奖励替换等留待后续。

## 冻结模型与速度诊断

```bash
bash run_batch16.sh diagnose --baseline-seeds 901 --frozen B14-F1 B14-F4 --suites scan drag primary --trace
# 若所有历史权重齐全，省略筛选参数即可跑 901、902、903 三组
bash run_batch16.sh diagnose --trace
```

默认读取 runs/b14/seed_901/{F1/best.pt,F4/best.pt,R0/last.pt} 与 runs/b15/train/901/plain/last.pt，其他种子同理。可用 --b14 和 --b15 指定各批根目录。diagnose 与 all 独立。diagnose --smoke 用合成初始化检查接口，不读取旧权重。正式结果保存检查点哈希与来源轮次。

| 套件 | 内容 |
|---|---|
| primary | 直线、综合，初始深度 10 m，静止与同速起步，2、2.25、2.5、2.75、3 m/s |
| screen | 加入圆周、±10% 框尺度偏差，1.5、2、2.5、3 m/s |
| scan / drag | 0～5 m/s 共 12 档，drag 交叉 6 档二次阻力 |
| scale | 固定尺度偏差、游走、混合、漂移、抖动 |
| B / D / long | 距离×速度、轨迹×干扰、600 s 长时任务 |
| history / near | C01～C08 课程保留与 T01～T08 近距回归，沿用各自的指标 |

```bash
bash run_batch16.sh eval --arms H0 K1 K2 K3 --suites primary screen scale B D near history long --checkpoints best last
bash run_batch16.sh compare
# 锁定候选后再用新训练种子和留出场景。以下以 H2 为例
bash run_batch16.sh train --arms H2 --seeds 1602 1603 1604
bash run_batch16.sh eval --arms H2 --seeds 1602 1603 1604 --heldout --suites primary history D
```

## 复核结果

主指标 score 为 180 s 回合去掉前 40 s 后，位置误差 <3 m 且归一化中心误差 <0.1 的时间占比。提前失败后余下各帧记零。success 要求完整且占比至少 90%。B 预热 80 s。开发和留出各 3 个场景种子，各场景每种子 8 回合。配对键为评估种子、场景和槽位。单训练种子仅供筛选。

- train/种子/分支/train.csv 记录交互、梯度更新、资源、回报和验证结果。state.pt 供恢复，best.pt 和 last.pt 供评估。
- overall.csv 为总表，starts.csv 拆分起步条件，scenes.csv 逐场景。paired.csv 记录模型减基准的差值，factorial.csv 在 M 组四项齐全后给出百分点差和交互效应。看 n 和有效样本数，未完成时仅作进度参考。
- bench 下保留逐回合数据。末段偏差只统计完整回合，正值表示距离偏远。诊断奖励分量按开局至首次失败帧或回合结束求均值。--trace 额外保存每个场景首个槽位的 5 Hz NPZ，读取时使用 live 掩码。history 和 near 不输出 NPZ。

```bash
find runs/b16/full -type f \( -name '*.csv' -o -name '*.json' \) -print | zip -@ b16_results.zip
```

## V0 独立检查

请在 [D-VAT 官方仓库](https://github.com/isarlab-department-engineering/d-vat) 对应的 Python 环境中准备预训练模型、定制版 SB3 和 UE4 VAT.exe，启动场景后从本仓库运行，路径替换为实际位置。

```bash
python follow/batch16/vat.py --repo /path/to/d-vat --weights /path/to/SAC_0.zip --out runs/v0 --episodes 20
```

每次指定新输出目录。适配器使用 0.05 s 步长、3 帧缓存和 0.5 m 参考距离，在 episodes.csv 记录实际执行帧的四项分数、步数、峰值速度和回报。场景与速度由上游环境控制，需要单独核对。该协议与项目的 10 m 检测框跟随不能直接混排。仓库自检仅覆盖评分函数，完整联调需要上游模拟器和权重。
