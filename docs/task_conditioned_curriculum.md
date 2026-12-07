# 任务条件化的 DAgger＋PPO 课程（Course 19）

本版本保留原 59 关的路线与任务分类，增加独立训练入口。网络直接输出三轴期望速度动作，经过公共的速度/姿态控制器执行。训练教师只提供 DAgger 标签；部署学生和评估学生不调用 PD 教师，也没有运行时 PD 残差叠加。

原来的课程训练入口、PD 时钟/积分/扰动观测器诊断和纯比例导引实验均保留。新入口的 checkpoint schema 与旧版不同，旧入口和旧轨迹渲染器不能直接读取新检查点。

清理前生成的存档在原版本中续训或复评。使用[历史存档指南](legacy_experiments.md#course-19-旧存档)选择匹配的 Git 提交。

## 1. 教师与基线的角色

| 名称 | 用途 | 允许的信息 |
|---|---|---|
| 教师 `route_pd` | 跟随、持续跟踪的 DAgger 标签 | 延迟自身状态、当前发布的参考位置/速度/加速度 |
| 教师 `goal_pd` | 固定或动态交会的 DAgger 标签 | 延迟自身状态、已知固定航点或当前目标状态 |
| 特权教师 | 独立消融训练方案 | 上述信息，以及仿真真实风与阻力 |
| 基线 `route_pd` | 所有课程的独立评估 | 与普通教师相同，无真实风/阻力补偿 |
| 基线 `aligned_route_pd` | 时间对齐 PD 对照 | 同上，以及观测时间戳；使用匀速自身状态外推 |
| 基线 `goal_pd` | 交会课程的独立评估 | 当前目标/已知静止航点与延迟自身状态 |

两个角色可以共享 PD 数学形式，但使用不同的角色对象和配置。代码拒绝创建特权评估基线。所有对照共用相同场景、控制周期、物理参数、速度限制及终止检测，并记录初始场景哈希。

`route_pd` 是当前参考加速度前馈加 PD 反馈，默认 Kp=1.15、Kd=1.85。`goal_pd` 将位置目标改为实际目标位置；静止目标的目标速度、加速度为零。动态目标使用当前发布的状态，不读取未来轨迹。它与时序航线 PD 的规划方式不同，结果分别报告。基线增益应在开发集选择后冻结。

特权教师的风/阻力只用于标签，既不进入学生观测，也不进入评估基线。学习奖励使用仿真真实状态，这不等于把真实状态输入部署策略。

## 2. 三类任务与逐步奖励

| 关卡 | 类型 | 目标与终止 |
|---|---|---|
| 1–17 | `follow` | 保持 8–12 m 间距与期望跟随位置，沿用原时间占比/连续保持标准；小于 5 m 安全停止 |
| 18–23 | `reach` | 首次进入固定航点 1 m 区域，在截止前成功 |
| 24–59 | `track` | 持续跟踪当前时序参考，沿用暖机后误差不超过 1 m 的时间占比标准 |
| 可选 60–65 | `reach` | 从目标区域外出发，首次进入运动目标 1 m 区域 |

每类任务共用一套权重。课程改变速度、距离、风、延迟、转弯与时长，不为单独关卡重写奖励。

### 跟随

逐秒奖励由位置质量收益、处于间距带的收益、位置误差、速度误差和间距带外误差组成。质量收益为 `quality_weight * exp(-(position_error/position_scale)^2)`；误差成本使用按物理尺度归一化后、上限为 `cost_clip` 的平方误差。

间距误差是 `max(8-gap,0)+max(gap-12,0)`，不是目标间距越小越好。位置误差对应原航线生成器提供的期望跟随位置，防止只保持径向距离而飞到目标前方或侧面。完整回合继续运行，短暂满足 2 s 的初级标准不会让训练提前结束。

### 首次交会

每步有 `-time_cost * dt`，首次进入有成功奖励，真实截止仍未到达有超时处罚。距离势能为：

`Phi(d) = far_fraction*exp(-d/far_scale_m) + (1-far_fraction)*exp(-d/near_scale_m)`。

默认远尺度 300 m、近尺度 12 m、远尺度占比 0.75。CPA 和闭合速度已经提供独立权重，主配置两者为零，便于后续消融；不预先假定添加它们一定改善结果。

首次进入采用相邻控制时刻间的相对位置线段与球相交检测，减少高速掠过的漏检。固定航点的半径和截止时间保持原定义，检测比原控制时刻端点检测更细；所有新对照共用同一检测。交会时间在该线段内插值，属于控制周期内的线性近似。

### 持续跟踪

逐秒位置质量收益和位置/速度误差成本贯穿回合，首次进入误差区间不会结束任务。没有“尽快结束回合”的时间成本。评分仍使用原始暖机期与跟踪占比，不能用首次进入成功代替持续成功。

### 公共项

- 势能差分为 `potential_weight * (gamma*Phi_next-Phi)`。跟随/跟踪的势能为 `exp(-position_error/position_scale_m)`。
- 动作平滑成本由相邻期望速度变化除以 dt 得到指令加速度，再按 5 m/s² 归一化、限幅；不直接惩罚高速飞行本身。
- 速度和倾角的软风险成本按 dt 积分。
- 约束失败处罚为 `failure_penalty + failure_remaining_cost_per_s*remaining_time`。剩余时间项用于避免通过提前失败逃避后续误差成本。默认 4/s 超过当前配置有效运行时的最大逐秒负成本；修改成本权重时也应检查这个关系。

默认跟随/跟踪的单次位置质量权重 1，位置成本 0.3、速度成本 0.1；跟随额外有带内收益 0.5、间距成本 0.25。交会成功奖励 30、超时处罚 25、逐秒时间成本 0.03。完整权重以 YAML 为准，并在 `launch.json` 原样保存。

40° 是公共低层控制器的期望倾角限幅；65° 是实际姿态的硬停止边界，两者含义不同。公共速度安全边界为实际三维速度 45 m/s，推力比载荷边界为 2.5 g。推力比载荷定义为 `thrust/mass_ratio/gravity`，不应直接写成总气动力过载。硬速度/姿态/载荷检查与报告在 20 ms 决策时刻进行，边界和跟随最小间距仍在原物理子步检查。45 m/s 是允许上限，动力学与 40° 倾角并不保证能达到该速度。

## 3. 48 维条件观测

| 分量 | 维数 |
|---|---:|
| 原当前及历史轨迹误差、参考速度/加速度、剩余比例 | 25 |
| 原动作缩放上下文 | 3 |
| follow/reach/track 任务 one-hot | 3 |
| 当前目标相对位置的 asinh 缩放 | 3 |
| 当前目标速度 / 30 | 3 |
| 协作标记相对位置 / 10；其他任务为零 | 3 |
| 捕获半径、名义间距、精度容差 | 3 |
| 剩余绝对时间、观测年龄 | 2 |
| 上一次执行的归一化速度动作 | 3 |

Actor 和 Critic 都接收这些条件。动态任务只暴露当前发布的状态；静止航点在 reset 时已知，所以允许读取其固定位置。各课程沿用原动作缩放，高速课程有更大的动作范围，最终公共三维指令范数仍限于 45 m/s。

## 4. DAgger 与 PPO 的执行顺序

每关每轮执行：

1. 采集当前课程，并从已完成课程中按任务类别各采样一关。
2. 查询该任务对应教师，对学生访问状态标注。第一轮教师执行比例为 1，随后按 0.5 的倍率降低；默认每 4 个决策时刻保存一次标签。
3. 在按课程限额的 CPU 标签池上更新 Actor。默认每关保留最多 12000 对状态/动作，拟合批次一半来自当前关，另一半来自已有课程。
4. `dagger_ppo` 方案用刚更新的策略重新采集 PPO 轨迹，对当前课程及选中的旧课程执行 PPO。`dagger_only` 跳过此步。
5. 每个 PPO 片段采样时冻结策略，更新后丢弃该片段，再用新策略继续同一环境。默认片段 512 步，但不会因此重置仍未完成的回合。
6. 开发集检查当前关。旧关回归记录警告，不阻止当前关推进；当前关连续两次满足成功率和安全要求后推进。达到每关轮数上限仍未通过则保存并停止。

PPO 不使用旧教师轨迹计算优势。教师历史数据只用于监督拟合，PPO 的旧课程保留由当前策略重新采样完成。监督更新次数逐轮衰减，但保留下限，以便兼顾任务优化和基础能力。

折扣和 GAE 以物理时间配置：`gamma=exp(-dt/discount_time_s)`，`lambda=exp(-dt/advantage_time_s)`。跟随折扣时间 60 s，交会和跟踪为 120 s；GAE 时间分别为 3/5/3 s。这些是实验起点，并未证明最优。

成功、约束失败、真实任务截止均为终止，不做价值 bootstrap，终止势能为零；普通 PPO 采样边界保留势能和价值 bootstrap。死亡槽位不会进入 PPO 更新。每轮日志保存实际 PPO 更新数、样本数、终止事件数及采样是否完整。

## 5. 实验配置

| 原 59 关 | 加入动态交会后的 65 关 | 用途 |
|---|---|---|
| `19_dagger_only_59.yaml` | `19_dagger_only_65.yaml` | 同架构、同任务的纯 DAgger 对照 |
| `19_dagger_ppo_59.yaml` | `19_dagger_ppo_65.yaml` | 普通教师＋DAgger＋实际 PPO 主实验 |
| `19_privileged_teacher_59.yaml` | `19_privileged_teacher_65.yaml` | 只改变教师特权信息的消融 |

65 关版本追加：低速直线、低速变速、低速转弯叠加风延迟、10 m/s 直线、20 m/s 风延迟、随机综合峰值 30 m/s 动态首次交会。初始距离为 30–240 m，按课程增加；10/20 m/s 动态交会的截止时间扩展为 60 s。新目标轨迹复用已有生成器，仅发布当前状态，并非对抗式响应目标。高难度是否可达、是否通过仍需实验判断。

## 6. 远程 GPU 运行

使用 Python 3.10+、Git，以及适合服务器驱动的 CUDA 版 PyTorch。项目安装不会替换已满足要求的 Torch。

```bash
git fetch origin
git switch --track origin/experiment/course19-task-conditioned-dagger-ppo
python -m pip install -e '.[curriculum]'

python scripts/run_task_conditioned_curriculum.py validate \
  --experiment configs/task_conditioned/19_dagger_ppo_65.yaml

python scripts/run_task_conditioned_curriculum.py smoke \
  --experiment configs/task_conditioned/19_dagger_ppo_65.yaml \
  --device cuda --out runs/course19_smoke
```

从头训练完整 65 关：

```bash
CUDA_VISIBLE_DEVICES=0 nohup python -u scripts/run_task_conditioned_curriculum.py train \
  --experiment configs/task_conditioned/19_dagger_ppo_65.yaml \
  --seed 71 --device cuda --out runs/course19_65/seed_71 \
  > course19_65_seed71.log 2>&1 &
```

只训练原 59 关时，将实验文件改为 `19_dagger_ppo_59.yaml`。为同一课程集合做对照时分别替换为对应的 `dagger_only` 和 `privileged_teacher` 文件，并使用独立输出目录。建议先运行一个种子检查速度及学习曲线，再运行 71、171、271 三个训练种子。

`--device cuda` 同时把物理仿真、观测和网络放在 GPU；场景随机生成仍在 CPU，生成后一次性转移。默认当前关 256 个并行环境、每个选中的旧关 64 个。需要调规模时复制实验 YAML，修改 `parallel_envs`、`retention_envs`，保留新文件用于后续训练和评估；修改配置会改变实验身份。

恢复新版本训练：

```bash
python -u scripts/run_task_conditioned_curriculum.py train \
  --experiment configs/task_conditioned/19_dagger_ppo_65.yaml \
  --seed 71 --device cuda --out runs/course19_65/seed_71 --resume
```

每轮结束保存 `last.pt`、`progress.json`；通过课程保存 `last_accepted.pt`。保存内容包括模型、Actor/Critic 优化器、标签回放池、课程进度和随机数状态。恢复发生在完整轮次边界；中断的一轮会从上一次保存点重做。`--through-level 5` 可在完成前 5 关后主动结束，之后去掉该选项并加 `--resume` 继续。达到当前关训练预算而停止时，恢复不会自动扩大预算。

新实验默认从随机参数开始，不需要旧模型文件。可选 `--init-legacy /path/to/last_accepted.pt` 只迁移相同隐藏层尺寸的旧 28 维 Actor：前 28 列权重复制、新条件列置零；Critic 和优化器重新初始化，从第 1 关训练。这不继承旧版通过关数。默认 Actor 的 64×64 隐藏层与此前模型匹配。

## 7. 完整 PD 对比评估

先冻结一个检查点，再评估所有课程：

```bash
cp runs/course19_65/seed_71/last_accepted.pt runs/course19_65/seed_71/evaluation_policy.pt
python -u scripts/run_task_conditioned_curriculum.py evaluate \
  --experiment configs/task_conditioned/19_dagger_ppo_65.yaml \
  --checkpoint runs/course19_65/seed_71/evaluation_policy.pt \
  --split holdout --device cuda --out runs/course19_65/seed_71/evaluation
```

默认 4 个独立场景种子，每种子每关 32 回合，所有适用 PD 方法与学生成对运行。`goal_pd` 只在交会课程运行。保存逐回合成功、间距占比、跟踪误差、交会时间、端速、控制周期采样的最高速度/姿态/推力比载荷、奖励分项，以及初始场景哈希。

`comparison.json` 包含逐课程、逐任务类别的成绩及成对胜负。交会同时报告成功条件下时间和失败按截止时间计入的平均时间，防止只比较少数成功回合。文件记录模型实际通过关数，不能把未通过课程当成已学会。

多个 GPU/进程可分片：在同一输出目录分别运行 `--shard 1/2` 和 `--shard 2/2`，每个 `(关卡,场景种子)` 的所有方法留在同一分片。完成后不带 `--shard` 再运行同一命令，已有记录会验证并复用，再生成完整 `comparison.json`。

开发与独立评估种子分离，训练场景使用独立的大整数种子域。独立集用于最终报告；根据结果修改方法后，应另设新的确认集。不同训练种子的结果分别保留，避免把单个模型的多个回合当成多个独立训练实验。

## 8. 验证范围

```bash
python -m unittest discover -s tests -v
```

新增测试覆盖全部课程的观测与教师动作、特权信息隔离、跟随间距奖励、持续跟踪终止语义、交会线段检测、势能终止、PPO 分段持续采样、Actor/Critic 实际更新及断点恢复参数一致性。有 CUDA 时会额外运行设备上的仿真和 PPO 测试，无 CUDA 时该项明确跳过。

本次本地验证不等于 59/65 关训练通过，也不构成新算法优于 PD 的证据。GPU 吞吐、完整成功率与泛化性能需要服务器上的上述成组实验确认。
