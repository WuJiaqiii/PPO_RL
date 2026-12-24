# Batch29 后续方法调研与实验规划

日期：2026-12-24

## 0. 结论先行

当前 8 次 PPO 的结果说明：**瓶颈主要不在“PPO 更新次数不够”，而在终端视线/FOV 保持和高速度下的几何制导。**

- 固定翼固定控制器：8/30 捕获；22 次失败全部是 `visibility`。
- 其中 7 次失败时目标已经到过 **1 m 以内**，但目标在捕获判定前丢失可见性。
- 22 次失败中 15 次最小距离小于 5 m，另外 3 次超过 20 m，来自 `turns/mixed` 的机动目标跟踪失败。
- PPO best 11/30，但“到达 1 m 以内”的回合数从 fixed 的 15 降到 14；它主要是在“更保住可见性”和“更靠近目标”之间换平衡，并没有同时解决两件事。
- 因此建议下一步按 **诊断 → 终端制导 → FOV/视觉 → 分层/残差 RL → 高保真度与实机** 的顺序推进，而不要先把 8 次训练直接扩成 96 次。

当前数据的直接证据：

| 模型 | 可见捕获 | 失败数 | 失败时 min≤1 m | 失败时 min≤5 m | min>20 m |
|---|---:|---:|---:|---:|---:|
| fixed | 8/30 | 22 | 7 | 15 | 3 |
| best（第 4 次更新） | 11/30 | 19 | 3 | 13 | 3 |
| last（第 8 次更新） | 7/30 | 23 | 7 | 17 | 3 |

> 注：这里“min≤1 m”是失败回合在终止前达到过的最小距离，不代表当时满足捕获的可见性/安全条件。现有 `require_visible` 会在目标可见性丢失时终止；要严格得到“纯几何进入率”，需要新增 shadow 模式，在丢失可见性后继续积分但只记录几何事件，不改变正式判分。

另外，`best` 相对 `fixed` 的可见捕获是 4 个回合变好、1 个变坏；两者共同成功的 7 个回合中，捕获时间配对差的中位数是 0.0 s。也就是说，**目前没有看到稳定的终端时间收益**；收益主要是“多抓到了一些案例”。

---

## 1. 当前失败机理

### 1.1 两类失败

**A. 终端 FOV/视线保持失败（主要）**

- fixed 的 22 次失败中有 15 次最小距离 <5 m，7 次 <1 m。
- 所有失败标签都是 `visibility`。
- 典型情况：目标已接近到 0.6–0.9 m，但机体/相机姿态没有在捕获窗口内把目标保持在图像 FOV 中，或可见性在捕获判定前一刻丢失。
- 这不是简单“追踪距离不够”，而是 **接近几何 + 观测几何没有同时满足**。
- 1 m 球、100 m/s 目标、125 m/s 追踪机：相对速度 25 m/s 时穿过球直径仅约 80 ms，50 Hz 控制大约只有 4 个控制步；可见性/捕获窗口极窄。

**B. 机动目标制导失败（次要但重要）**

- 3 次失败的最小距离 >20 m，集中在 `turns` 和 `mixed`。
- 这些失败不能用终端可见性解释，是目标转弯/混合机动下，当前“位置误差 → 速度/姿态”的比例制导缺少目标加速度前馈和拦截几何。
- Current fixed-wing turn constraint: bank 60°、速度 100 m/s 时最大水平转弯率约 0.17 rad/s，对应转弯半径约 589 m；目标本身转弯较缓，但初始横向/纵向偏移、延迟和目标加速度仍会造成大偏差。

### 1.2 按目标族

| 目标族 | fixed | best | 主要现象 |
|---|---:|---:|---|
| retain | 4/6 | 5/6 | 近距 FOV/终端捕获 |
| surge | 0/6 | 2/6 | 最小距离很小但可见性失败 |
| turns | 2/6 | 1/6 | 大偏差 + 终端可见性 |
| climb | 2/6 | 3/6 | 近距可见性 |
| mixed | 0/6 | 0/6 | 组合机动下跟踪与终端均不足 |

### 1.3 对 PPO 的判断

- 当前 8 次更新、best 在第 4 次、last 在第 8 次；last 反而下降，说明现有奖励/动作空间下容易过训练或选错平衡点。
- 训练日志中捕获相关信号很稀疏（capture rate 接近 0），策略大部分时间在学“密集奖励”而不是成功终端。
- Batch28 在 50/70 m/s 上已经观察到 96 次大规模 PPO 没有超过固定控制器；Batch29 的更高速度和 1 m 捕获更难，不能假设“加大 PPO 轮数”自然有效。
- **现在最应该改的是基线和观测几何；PPO 作为残差/分层策略，应在强解析基线之后训练。**

---

## 2. 方法调研

先给出方法族对比，后面再展开：

| 方法族 | 代表方法 | 主要解决 | 主要局限 | 对 B29 的优先级 |
|---|---|---|---|---|
| 几何制导 | PP / PN / APN / BPNG / capture-angle | 拦截几何、目标加速度、终端接近角 | 约束处理弱；需目标估计与滚转映射 | **最高** |
| 时间最优/规划 | Dubins / SCP / 最小时间拦截 | 初始几何可达性、上界与参考 | 离线或计算重；目标未来未知 | 高（先做可达性） |
| 约束预测控制 | NMPC、CBF、perception-aware MPC、ISB-NMPC | 同时处理动力学、滚转、FOV、可见性 | 模型/计算/调参成本高 | 中高 |
| 视觉伺服与主动视觉 | IBVS、延迟滤波、pan-tilt、sector LOS | 目标跟踪、FOV 保持、延迟补偿 | 固定翼与四旋翼控制分配不同；硬件 | **最高之一** |
| 学习控制 | 残差 PPO/SAC、分层 RL、RL-PN、curriculum | 适应未知目标/扰动、终端微调 | 样本、非平稳、奖励设计、验证难 | 中（强基线之后） |
| 高保真与实机 | 控制面/配平/空速/执行器/风扰 | 真实可行性、sim-to-real | 建模和实机成本 | 并行、后续 |

下面按“对当前问题最相关”的程度分组，而不是按论文时间排序。文献中的飞行器/目标速度与 Batch29 不完全相同，迁移时需要重新验证约束。

### 2.1 几何制导与终端制导

**方法族：**

1. **Pure Pursuit（PP）/ Lead Pursuit**
   - 追踪机始终指向目标或提前量点；实现简单、可解释。
   - 局限：对机动目标和终端转角敏感，目标丢失前容易产生大侧向误差。
   - 适合作为最弱基线，而不是最终方案。

2. **Proportional Navigation（PN）/ Augmented PN（APN）**
   - 以视线角速率驱动法向加速度，`a_cmd = N V_c \dot{\lambda}`；APN 增加目标加速度前馈。
   - 更适合拦截机动目标，终端过载和脱靶量通常优于纯追踪。
   - 对固定翼需要把法向加速度映射到 **滚转/升力/俯仰**，并处理 60° 滚转和速度/推力约束。
   - 对当前 `turns/mixed` 的大偏差，APN，尤其是带目标加速度估计的 APN，是第一优先解析基线。

3. **Biased/Impact-Angle PN 与 Capture-Angle PN**
   - 在终端对视线角/接近角加偏置，使目标在捕获时位于机头前方/相机 FOV 内，而不是从侧方或后方掠过。
   - 对“1 m 球 + 视觉可见”的首次进入任务，**接近方向本身就是任务约束**；这不是额外的审美要求，而是可见捕获的物理前提。
   - 建议把终端制导从“指向目标当前位置”改为“按捕获角进入球体”，并把捕获角与相机 FOV 余量绑定。

4. **Minimum-Time Interception / Dubins / SCP**
   - Dubins 车辆最短时间拦截和顺序凸规划（SCP）可处理固定翼最小速度、转弯半径、初始航向和终端捕获区。
   - 适合做初始几何/中制导的可行性和上界分析，而不是实时闭环的替代。
   - 当前初始偏移随机，可先用该方法回答“在 60–250 m 初始深度下，1 m 球在几何上是否可达、最短时间是多少”。

**对本项目的映射：**

- 现阶段控制器用目标位置误差生成速度/银行角，没有显式 PN/APN，也没有目标加速度前馈。
- 下一步应先实现并比较：`PP → PN → APN → 终端 capture-angle BPN`。
- 目标速度和位置估计已有滤波，但目标加速度只在滤波内部，未用于制导前馈；需要显式接入。
- 对 `turns/mixed`，APN 的目标加速度项有望改善；对 `retain/surge/climb`，终端捕获角和 FOV 保持更关键。

References：
- [Time-optimal guidance for intercepting moving targets by Dubins vehicles](https://www.sciencedirect.com/science/article/abs/pii/S0005109821000777)
- [Time-to-Intercept Adaptive Sequential Convex Programming for Fixed-Wing UAV Evasion Against Kamikaze Interceptors](https://ieeexplore.ieee.org/document/11672487)
- [Computing the Minimum-Time Interception of a Moving Target](https://rd.springer.com/article/10.1007/s10957-024-02487-2)
- [Autonomous Tracking and Terminal Guidance of Moving Targets for Fixed-Wing UAVs](https://arxiv.org/abs/2607.12801)

### 2.2 FOV 约束、主动视觉与视觉伺服

当前最直接的失败模式是目标离开相机 FOV。相关方法可分三条：

1. **FOV/LOS 约束制导**
   - 把“目标在图像中的投影/视线角”作为状态约束，在制导层限制机动，使目标留在 FOV 内。
   - 代表工作：`Planar-Sector LOS` 用非对称扇区约束，放宽纵向图像误差、收紧横向图像误差，以在保持可见性的同时保留机动能力；该方法已在带下视相机的升力翼四旋翼上实现室外拦截。其“可见性与机动性耦合”的建模方式可直接迁移到固定翼，但固定翼的滚转/升力约束更强。
   - `ISB-NMPC` 将球面视线预测与四旋翼动力学联合优化，强调“接近”和“可见性”的耦合，报告 86.7% 拦截率和 99.11% 平均可见时间；说明把 FOV 作为预测控制目标而不是事后筛选非常关键。
   - 对当前 B29：应至少加入 `FOV margin` 惩罚/约束和终端捕获角；更理想是 CBF/约束 NMPC。

2. **图像伺服 / 目标居中**
   - IBVS + PNG + 延迟卡尔曼滤波 + FOV holding controller；在四旋翼上报告 CEP 0.089 m、风况下 >80% 拦截。
   - 与我们的任务不同之处：四旋翼能悬停和任意推力方向；固定翼需要在前进速度下用滚转/升力转弯，不能直接照搬控制分配。
   - 可借鉴：用图像误差直接形成终端引导，使用延迟补偿，不要让控制器把“目标丢失”误当作零误差。

3. **Pan-Tilt / 主动视觉**
   - 固定翼终端制导代表工作把 YOLO 检测 + UKF、NMPC + CBF 防自遮挡、终端 BPNG 组合到三阶段框架中；相机为 pan-tilt，能解耦机体姿态与目标指向。
   - 对当前固定相机：**FOV 失败可能不是靠多训练能解决的**，而是观测几何与任务设计问题。建议同时准备两条线：
     - A：固定相机 + FOV 约束/捕获角/终端滚转控制（保持原硬件假设，更难）；
     - B：增加 2 轴 pan-tilt 仿真模型，把相机指向与机体解耦（更接近上述文献，也更可能达到高可见捕获率）。

References：
- [Planar-Sector LOS Guidance for Interception of Agile Targets with Lifting-Wing Quadcopters](https://arxiv.org/abs/2606.10639)
- [ISB-NMPC: Interception-Oriented Spherical-Bearing Nonlinear Model Predictive Control for Quadrotors](https://arxiv.org/abs/2610.34789)
- [Precise Interception Flight Targets by Image-based Visual Servoing of Multicopter](https://arxiv.org/abs/2409.17497)
- [Autonomous Tracking and Terminal Guidance of Moving Targets for Fixed-Wing UAVs](https://arxiv.org/abs/2607.12801)
- [Perception-Aware Model Predictive Visual Servoing for Fixed-Wing UAVs in Target Tracking](https://ieeexplore.ieee.org/document/10240055)
- [Image-Based Distributed Predictive Visual Servo Control for Cooperative Tracking of Multiple Fixed-Wing UAVs](https://ieeexplore.ieee.org/abstract/document/10564144)

### 2.3 安全约束下的强化学习

当前 PPO 是“基线 + 残差”，方向正确，但有几个问题：

- 训练/测试只 8 次更新、2 个测试种子；成功信号稀疏。
- 奖励没有显式 FOV/LOS 约束，策略可以在“接近”和“可见”之间做有利但任务不希望的交换（当前 best 的行为正是这种迹象）。
- 动作直接作用于油门和角速率，尚未做安全包线投影/错误动作保护。
- 终端阶段和远距跟踪阶段共用同一策略，没有显式分相；临界终端需要不同的奖励/动作尺度。

值得借鉴的方向：

1. **Autopilot-Preserving Residual RL / safety shield**
   - 保持经典自动驾驶层不变，RL 只输出有限、受限的指令残差；修改后的参考在被送到自动驾驶前投影到可接受包线，保留 no-op fallback。
   - 这与我们的“基线 + 残差”最兼容，且比端到端动作更容易调试/验证。
   - 该工作还提示：不能只看一个指标，RL 可能改善跟踪误差但增加空速误差；需要多指标同时报告。

2. **RL 参数化制导 / learned PN correction**
   - 让 RL 调整 PN/APN 的增益、捕获角或终端开关，而不是直接输出舵面；对 FOV 约束的 DRL-PN 工作显示，这类方法能在高机动目标下兼顾 FOV。
   - 适合当前阶段：在 APN/BPNG 已经很强后，学 terminal residual/gain，而不是重造一个黑箱。

3. **分层/多阶段与 Curriculum**
   - 固定翼追逃的 RL 工作强调固定翼最小速度、转弯半径和连续动作空间带来的困难；self-play/curriculum 是常用手段。
   - 也有固定翼 6-DOF 敏捷航点跟踪工作把 PPO 放在 guidance level，证明“RL 在制导层”比在舵面层更容易稳定。
   - 当前应先做：`retain/surge` → `turns` → `climb/mixed`；`jitter=0` → 0.25 → 延迟/风；不同初始深度。目标族只能用于训练，另留测试族/种子。
   - 不要先做 adversary self-play：当前目标是给定的 100 m/s 轨迹族；先掌握已知目标族，再考虑对抗。

4. **奖励再设计**
   - 建议拆成：终端可见捕获（主奖励）、几何进入/最小距离（辅助但不等于成功）、FOV margin/LOS 丢失（惩罚）、时间、能量/倾角/角速率、目标加速度前馈项。
   - 当前 reward 的 progress+time+action+attitude 对“在末端把目标保持在画面里”没有直接梯度；增加 **FOV margin/LOS 角速率/可见时间**项。
   - 用 terminal phase 单独奖励，避免远距均匀 progress 配平。
   - 做 reward ablation，并保留 best/last + 多个训练种子，防止只报告单个最佳。

References：
- [Autopilot-Preserving Residual Q-Learning with HJB-Inspired Finite-Action Risk Filtering for Fixed-Wing UAV Command Supervision](https://arxiv.org/abs/2606.01397)
- [Deep Reinforcement Learning Proportional Navigation Guidance Law Against High-Speed Maneuvering Targets Considering Field-of-View Limit](https://ieeexplore.ieee.org/document/11060829)
- [A reinforcement learning based hybrid strategy for 6-DOF fixed-wing UAV agile waypoint tracking](https://www.sciencedirect.com/science/article/abs/pii/S1270963826014872)
- [Distributed Pursuit-Evasion Game Decision-Making Based on Multi-Agent Deep Reinforcement Learning](https://doi.org/10.3390/electronics14112141)
- [Intercepting Unauthorized Aerial Robots in Controlled Airspace Using Reinforcement Learning](https://arxiv.org/abs/2407.06909)

### 2.4 低层固定翼模型与真实度

当前 B29 的固定翼是**角速率指令的简化 6-DOF 模型**：

- 没有独立副翼/升降舵/方向舵的气动与控制律；
- 没有螺旋桨前进比、发动机动态、螺旋桨陀螺力矩、结构/热限制；
- 没有严格的失速后/侧滑/偏航协调控制；
- `rate_gain=20` 的近场力矩反馈是研究级简化，不代表实机自动驾驶。

这意味着：

- 目前的结果适合做“制导/感知算法在高速度、有限滚转、首次进入任务中的相对比较”；
- 不能据此得出真实固定翼可做 100/125 m/s 1 m 球捕获的结论；
- 在进入实机前，需增加控制面模型、配平、失速、空速/推力动态、执行器延迟和自动 Throttle/Altitude/Hold，再进行 sim-to-real 和风扰验证。

建议把“高保真度”作为与算法路线并行的 E4，而不是等到最后才做；否则算法可能在简单模型上过拟合。

---

## 3. 建议的技术路线

### 3.0 路线图与决策门

| 阶段 | 时间 | 首要问题 | 主要输出 | 进入下一阶段的条件 |
|---|---:|---|---|---|
| E0 诊断 | 3–5 天 | 失败是几何、FOV 还是终止规则？ | shadow 几何进入、FOV/视线指标、扩展测试种子 | 能分出两类失败，并给出可信 CI |
| E1 终端制导 | 1–2 周 | APN/捕获角/FOV 制导能提升多少？ | PP/PN/APN/BPNG 对比 | 几何进入/可见捕获同时提升，不只是换案例 |
| E2 感知/FOV | 1–2 周 | 固定相机能否靠制导解决；是否必须 gimbal？ | 相机 FOV、sector/CBF、pan-tilt 模型、估计延迟 | 可见捕获接近几何进入，且 FOV 丢失率下降 |
| E3 学习 | 2–4 周 | 强基线后残差/分层 RL 是否有增量？ | 多训练种子 PPO/残差策略 | 对 E1/E2 最优解析基线有统计显著提升 |
| E4 保真/实机 | 并行/后续 | 真实固定翼是否做得到？ | 控制面/空速/执行器模型、风扰 | 仿真—实机迁移验证；不只是在简化模型中成立 |

**不建议的顺序：** 先把当前 8 次 PPO 扩成 96 次；这可能重复 Batch28 的“过训练但无实质收益”，而且当前奖励没有把 FOV 作为核心约束。

### 3.1 E0：诊断实验（最先做）

目标：把“物理几何”与“可见性”解耦，不再只用捕获率一个数字。

- 新增 shadow 模式：
  - 正式计分仍是“可见且安全进入”；
  - 同时记录“在丢失可见性后继续积分，假设目标状态可用”的几何最小距离/进入时间，仅用于诊断。
- 新增日志：
  - range、相对速度、closing speed、time-to-go；
  - target pixel/box、FOV margin（四边最小余量）；
  - LOS 角、LOS 角速率、target acceleration；
  - bank、pitch、body rate、throttle、是否饱和；
  - 每次 `visibility` 的丢失时刻、距离、相对速度、姿态。
- 对照：
  - `center_sigma=0` vs 0.25 vs 1.0；
  - 目标族：retain/surge/turns/climb/mixed；
  - 初始深度 60/150/250；
  - require_visible 开/关（仅诊断）；注意当前 visibility 也会触发终止，单纯关闭 require_visible 仍不能测纯几何，必须配合 shadow；
  - 初始偏移/随机种子。
- 样本：
  - 当前 30 个/模型太少；E0 至少 5 个测试种子 = 75 回合，正式对比建议 10 个测试种子 = 150 回合；
  - 每个目标族至少 30 回合，报告中位数、尾部分位和 Wilson/Clopper–Pearson 95% CI。
- 交付：
  - 一张失败帕累托图/表：几何进入、可见捕获、FOV 丢失、控制饱和各占多少；
  - 判断 E1 优先做 APN 还是 FOV/gimbal 的决策依据。

**判断规则：**
- 如果 shadow 几何进入率远高于可见捕获率（例如 >2×），主线应转向 FOV/相机/终端捕获角；
- 如果 `turns/mixed` 的 >5 m 失败占主导，主线应转向 APN/目标加速度/中制导；
- 如果两者都低，先改低层滚转/转弯和速度控制，再谈 RL。

### 3.2 E1：终端制导（解析基线）

推荐实现顺序：

1. 目标状态估计器输出位置、速度、加速度；
2. 中制导：PP/PN/APN 对比；使用 3D 拦截几何和 time-to-go；
3. 终端：在 `range < R_switch` 或 `t_go < T_switch` 切换至 capture-angle BPNG/带目标的终端导引；
4. 速度管理：速度指令随 time-to-go 调整，避免 125 m/s 直接穿过 1 m 球；
5. FOV/look-angle 约束：加入 sector/barrier 项，至少对边缘惩罚；
6. 保持现有 `require_visible` 正式判分不变，shadow 模式作为辅助指标。

实验矩阵：

| 控制器 | 目标族 | 主要假设 |
|---|---|---|
| 当前 fixed | 全 5 族 | baseline |
| PP + current | 全 5 族 | 简单但可能末端差 |
| PN + current | 全 5 族 | 中距改善 |
| APN + target acc | 全 5 族 | turns/mixed 改善 |
| APN + capture-angle BPN | 全 5 族 | 终端可见/捕获改善 |
| APN + FOV barrier | 全 5 族 | 可见性改善 |
| 参考：Dubins/SCP 可达性 | 初始几何 | 几何上界，不直接作为在线法 |

成功标准（暂定，后续由 E0 校准）：

- `turns/mixed` 的 >5 m 失败明显下降；
- 可见捕获率相对 current 至少 +10 个百分点，且几何进入不下降；
- 中位捕获时间不劣化，最好降低；
- FOV 丢失导致终止的比例显著下降。

### 3.3 E2：FOV、相机与估计

在 E1 基线之上比较：

- 固定相机：
  - sector LOS / FOV barrier；
  - 终端机头指向与捕获角；
  - 可能需要在终端降低接近速度/增大时间窗口。
- Pan-tilt 相机：
  - 增加 2 轴 gimbal 模型，主动把目标保持在画面中心；
  - 与机体滚转/俯仰解耦；
  - 评估自遮挡、相机延迟、FOV/噪声。
- 估计：
  - 当前滤波 vs UKF/EKF；
  - 目标加速度估计；
  - 图像延迟（1–3 帧）和丢帧；
  - 目标重捕获/预测。
- 指标：
  - 目标在 FOV 内时间比例；
  - 最小 FOV margin；
  - 可见捕获/几何捕获比；
  - 每次 FOV 丢失的次数/持续时间；
  - 捕获时的相对速度与接近角。

**预期：** 若固定相机仍有大量 1 m 内 `visibility` 失败，gimbal 或终端捕获角应是主线，而不是继续加 PPO。FOV 约束与“接近”的权衡在 recent ICRA 工作中已有系统证据。

References：
- [Planar-Sector LOS Guidance for Interception of Agile Targets with Lifting-Wing Quadcopters](https://arxiv.org/abs/2606.10639)
- [ISB-NMPC: Interception-Oriented Spherical-Bearing Nonlinear Model Predictive Control for Quadrotors](https://arxiv.org/abs/2610.34789)
- [Autonomous Tracking and Terminal Guidance of Moving Targets for Fixed-Wing UAVs](https://arxiv.org/abs/2607.12801)
- [Observer error robust terminal LOS capture control under field-of-view constraints](https://www.sciencedirect.com/science/article/abs/pii/S0967066126006325)

### 3.4 E3：强化学习（在强基线之后）

建议将 RL 从“直接控制”改为“分层/残差”：

- **动作层**：
  - A：对 APN/BPNG 的增益/捕获角/终端开关做参数调整；
  - B：对速度/heading/altitude 指令加 constrained residue；
  - 不建议一开始直接学油门+三轴角速率。
- **安全层**：
  - 动作投影到可接受包线；
  - no-op fallback；
  - 保留当前 autopilot 作为唯一 actuator-facing controller；
  - 训练时即可检测控制饱和/失速/超速。
- **奖励**：
  - 可见捕获终局奖励；
  - 几何进入/最小距离的辅助 shaping；
  - FOV margin/可见时间/LOS 丢失惩罚；
  - 时间/能量/滚转/角速率；
  - 目标加速度/终端相对速度；避免“冲过去”式局部最优。
- **分相**：
  - 远距跟踪、中距制导、终端捕获使用不同动作尺度/策略；
  - 可先做 terminal-only residual，再扩展。
- **Curriculum / 多环境**：
  - 目标族、初始深度、初始偏移、目标加速度；
  - 相机 jitter、图像延迟、丢帧、风；
  - 从 `retain/surge` 到 `turns/climb/mixed`；
  - 测试目标/测试种子严格留出。
- **统计**：
  - 至少 3 个训练种子；
  - 每个训练种子至少 5–10 个测试种子；
  - 报告 mean±95% CI、best/last、paired bootstrap；
  - 不以单次 best 或单个测试种子作为结论。

**为什么不是现在直接做 96 次 PPO：**
- current 8 次 best 只在 4 次更新；last 已下降；
- 成功信号稀疏，且奖励未显式优化 FOV；
- 在几何/FOV 问题未解决前，PPO 很可能学到“换取可见性/接近”的局部折中，而不是解决关键约束；
- Batch28 的 96 次实验提供了“更大训练不一定改善”的直接反例。

### 3.5 E4：高保真度与真实平台

在算法主线之外并行：

- 固定翼 6-DOF 模型增加：
  - 控制面（aileron/elevator/rudder）和配平；
  - 升阻/迎角/侧滑/失速；
  - 推力/前进比/执行器动态；
  - 空速/高度/能量管理；
  - 自动驾驶（TECS/NDI/INDI 等）与速率限制；
  - 风、质量/惯量不确定性。
- 实机判断：
  - 100 m/s 目标、125 m/s 追踪需要真正的高速固定翼（喷气/涡桨/高性能电动）；当前 1 kg 简化模型不是实机证据；
  - T/W≈2 是高性能/靶机级，需结构、能源、电池/燃料与安全评估；
  - 10 km 场地、60 s 任务、1 m 捕获要带安全区和紧急中止；
  - 实机前先做硬件在环（HIL）和受控低风险飞行。

---

## 4. 建议的实验矩阵与评价协议

### 4.1 实验矩阵

| ID | 变量 | 固定项 | 主要指标 |
|---|---|---|---|
| E0a | shadow/require_visible；jitter；初始深度 | current fixed | min≤1、FOV margin、失败时刻 |
| E0b | 目标族、初始种子 | current fixed | 分族失败机理、CI |
| E1a | PP/PN/APN/BPNG | 5 族、5 测试种子 | 几何进入、可见捕获、捕获时间 |
| E1b | target acceleration 估计/前馈 | 同上 | turns/mixed |
| E1c | 捕获角/FOV barrier | 同上 | 可见/几何比 |
| E2a | 固定相机 vs pan-tilt | E1 best | FOV 丢失、可见捕获 |
| E2b | 噪声/延迟/丢帧 | 同上 | 鲁棒性 |
| E3a | PPO 残差/分层动作 | E1/E2 best | 可见捕获、CI、best/last |
| E3b | reward/FOV/curriculum/安全层 | 同上 | 消融 |
| E4 | 控制面/风/推力动态 | 最优策略 | 迁移退化、稳定裕度 |

### 4.2 指标

**主指标**

- 可见捕获率（`require_visible` 的正式任务）；
- 几何进入率（shadow 诊断）；
- 捕获时间中位数/尾部分位（p90）；
- 捕获时相对速度/接近角。

**诊断指标**

- 失败类别分布：visibility、timeout、envelope、speed、other；
- 最小距离、time-to-go、FOV margin 最小值/分布；
- 目标可见时间比例；
- LOS 丢失次数/持续时长；
- 初始目标像素与检测置信度（若接入检测）；
- 过冲/绕飞/回头次数。

**控制与安全指标**

- 峰值速度、倾角、滚转率、俯仰率、油门饱和比例；
- 过速/倾角/越界次数；
- 速度/姿态跟踪误差；
- 能量/电池消耗（高保真模型后）；
- 丢帧/延迟下捕获率下降。

**学习指标**

- 训练种子、更新步数；
- validation 选模、test 结果；
- best/last 差异；
- 训练捕获率、回报、KL、clip、entropy；
- 对最佳解析基线的 paired 改进和 95% CI。

### 4.3 样本量与统计

当前每模型 30 回合（2 测试种子），且每族仅 6 回合；这不足以支撑“PPO 是否有效”的强结论。建议：

- 初始诊断：5 测试种子 × 15 组合 = 75 回合/模型；
- 正式对比：10 测试种子 × 15 组合 = 150 回合/模型；每族 30；
- 每个训练策略至少 3 个训练种子；
- 训练/验证/测试种子分离（当前 validation 429099，test 429101/429102）；
- 报告每个训练种子的结果和汇总，不只报告单个 best；
- 使用配对 bootstrap/分层 bootstrap；捕获率用 Wilson 或 Clopper–Pearson 95% CI；
- 任何“改进”需同时报告：可见捕获、几何进入、捕获时间、FOV、控制代价。

### 4.4 基线与消融

- 基线：
  - current fixed；
  - current 8-update best/last；
  - PP/PN/APN/BPNG；
  - NMPC/约束优化（若实现）；
  - fixed camera vs pan-tilt；
  - 若仍做 RL：best analytic + residual / hierarchical。
- 消融：
  - 目标加速度前馈；
  - 捕获角；
  - FOV barrier；
  - 相机 gimbal；
  - 速度上限/终端减速；
  - 视觉噪声/延迟；
  - 初始深度；
  - PPO 动作层/奖励项/安全层/课程。
- 不比较 Batch28 的 50/70 数据作为同任务基线；只作难度/方法背景。

---

## 5. 主要风险与开放问题

1. **1 m 球 + 100/125 m/s + 固定相机** 可能本身就是一个很苛刻的可行域问题；如果是这样，必须接受“可见捕获”需要 pan-tilt/捕获角/更宽 FOV，而不能用“更多 PPO”掩盖。
2. **目标机动不可预测**：当前目标族是开环确定性轨迹，PPO 很容易拟合这些轨迹族；必须测试未见的加速度/转弯/初始偏移，并考虑目标逃逸对抗。
3. **固定翼低速/失速与转弯半径**：即使 T/W=2、速度 100 m/s，滚转/升力限制仍决定终端侧向能力；当前简化模型可能高估或低估真实能力。
4. **训练信号稀疏**：100/125 下成功捕获少，PPO 需要强 analytic prior、分相和更好的 reward；不要用 8 次更新的结果判断 RL 上限。
5. **多个随机初始偏移**：初始几何的方差可能大于算法差异；需要固定测试初始集并做配对。
6. **仿真到实机**：当前模型无控制面/真实气动；实机 125 m/s 需要全新平台和飞行包线验证。
7. **计算延迟/相机延迟**：高相对速度下 1–3 帧延迟可能直接决定 1 m 球是否能被看见/捕获；需要在 E2 显式加入。

---

## 6. 第一项具体行动：E0

如果只立即做一个实验，建议做 **E0 诊断**：

1. 在 `CaptureCampaign` 增加 shadow 几何记录（不改变正式判分）；
2. 记录每次 FOV 丢失时的 `range`、相对速度、姿态、FOV margin、LOS 角；
3. 用 5 个测试种子（75 回合）重跑 current fixed；
4. 同时跑 `center_sigma = 0 / 0.25 / 1.0` 和 shadow 诊断；`require_visible` 只影响捕获判定，当前 visibility 仍会终止，不能替代 shadow；
5. 产出一张表：`几何进入 / 可见捕获 / FOV 丢失 / 其他终止` 的分布，按目标族拆分。

这一步完成后应能明确回答：

- 当前最常见的失败究竟是“飞不到 1 m”还是“到了 1 m 但看不见”？
- `turns/mixed` 的失败是转弯能力、目标加速度，还是初始几何？
- 下一版应该优先改 APN/BPNG、FOV 约束，还是 pan-tilt？

**预期正确顺序不是“继续加大 PPO”，而是：先把可见性和几何进入的上界量出来，再用解析终制导把上界接近，最后让 RL 做残差。**

---

## 参考文献（按出现顺序）

1. Liou, W.-H., & Cheng, T.-H. *Autonomous Tracking and Terminal Guidance of Moving Targets for Fixed-Wing UAVs.* arXiv:2607.12801, 2026. https://arxiv.org/abs/2607.12801
2. Iscan, M., & Temiz, B. *Autopilot-Preserving Residual Q-Learning with HJB-Inspired Finite-Action Risk Filtering for Fixed-Wing UAV Command Supervision.* arXiv:2606.01397, 2026. https://arxiv.org/abs/2606.01397
3. Liu, L., et al. *Planar-Sector LOS Guidance for Interception of Agile Targets with Lifting-Wing Quadcopters.* ICRA 2026 / arXiv:2606.10639. https://arxiv.org/abs/2606.10639
4. Hong, L., et al. *ISB-NMPC: Interception-Oriented Spherical-Bearing Nonlinear Model Predictive Control for Quadrotors.* arXiv:2610.34789, 2026. https://arxiv.org/abs/2610.34789
5. Yan, H., et al. *Precise Interception Flight Targets by Image-based Visual Servoing of Multicopter.* arXiv:2409.17497, 2025. https://arxiv.org/abs/2409.17497
6. *Deep Reinforcement Learning Proportional Navigation Guidance Law Against High-Speed Maneuvering Targets Considering Field-of-View Limit.* IEEE, 2025. https://ieeexplore.ieee.org/document/11060829
7. *Observer error robust terminal LOS capture control under field-of-view constraints.* ISA Transactions / ScienceDirect, 2026. https://www.sciencedirect.com/science/article/abs/pii/S0967066126006325
8. *Perception-Aware Model Predictive Visual Servoing for Fixed-Wing Unmanned Aerial Vehicles in Target Tracking.* IEEE, 2023. https://ieeexplore.ieee.org/document/10240055
9. *Image-Based Distributed Predictive Visual Servo Control for Cooperative Tracking of Multiple Fixed-Wing UAVs.* IEEE, 2024. https://ieeexplore.ieee.org/abstract/document/10564144
10. *A reinforcement learning based hybrid strategy for 6-DOF fixed-wing UAV agile waypoint tracking.* Aerospace Science and Technology, 2026. https://www.sciencedirect.com/science/article/abs/pii/S1270963826014872
11. Lin, Y., Gao, H., & Xia, Y. *Distributed Pursuit-Evasion Game Decision-Making Based on Multi-Agent Deep Reinforcement Learning.* Electronics, 2025. https://doi.org/10.3390/electronics14112141
12. *Time-optimal guidance for intercepting moving targets by Dubins vehicles.* Automatica, 2021. https://www.sciencedirect.com/science/article/abs/pii/S0005109821000777
13. *Time-to-Intercept Adaptive Sequential Convex Programming for Fixed-Wing UAV Evasion Against Kamikaze Interceptors.* IEEE, 2026. https://ieeexplore.ieee.org/document/11672487
14. *Computing the Minimum-Time Interception of a Moving Target.* Journal of Optimization Theory and Applications, 2024. https://rd.springer.com/article/10.1007/s10957-024-02487-2
