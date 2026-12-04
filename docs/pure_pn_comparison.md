# 固定航点首达：纯比例导引、PD与冻结学生的配对实验

本实验增加传统制导基线，不修改原课程、训练、晋级或模型文件。默认使用原52关40°配置中的第18–23关，比较同一初始状态、同一风与延迟下，是否在原时限内首次进入固定虚拟航点的1m半径。

## 纯PN的具体定义

采用加速度垂直于本机速度的三维纯比例导引PPN：

```text
r = p_target - p_own
v_rel = v_target - v_own
Omega = cross(r, v_rel) / max(dot(r, r), 0.25**2)
a_PPN = N * cross(Omega, v_own)
```

本实验目标为固定航点，因此目标速度为零。N=3、4、5为事先声明的三个基线，全部保留在报告中。这里的PPN和垂直视线的TPN不同，也不是始终朝向目标的纯追踪PP。

主基线`ppn_3/4/5`采用恒速转向率参考实现：

```text
d(h_ref)/dt = N * cross(Omega, h_ref)
v_cmd = V_cruise * h_ref
```

`h_ref`从初始机体水平朝向出发，每20ms用Rodrigues旋转更新，保持单位长度；V_cruise为该静态航点任务在reset时公开的3.2–4.0m/s巡航设置，整回合固定。速度参考始终独立保持该标量速率，不使用距离或闭合速度来调速。原速度/姿态内环负责从静止起步并跟踪此参考。理想内环下，上述转向率关系对应PPN横向加速度；有限执行带宽、风和限幅会造成实际速度方向与参考方向的偏离，这正是闭环评估要测量的部分。

`ppn_acceleration_3`是单独的接口诊断组，直接将数学PPN加速度换算为速度指令，并以本机速度方向维持速率：

```text
a_speed = k_v * (V_cruise - norm(v_own)) * unit(v_own)
v_cmd = v_own + (a_PPN + a_speed) / k_v
```

只有诊断组在低于0.5m/s时使用初始机体方向建立推进。初始垂向速度、延迟和风会使该直接接法与恒速参考接法不同，报告不会把它们混为同一实现。`pn.acceleration_speed_hold=false`只关闭诊断组的速度保持；只有横向加速度的PN在严格静止时无法产生前进加速度，这属于接口退化诊断。

“纯”指目标制导采用PN，不表示移除飞行器需要的推进与内环。两种接法都没有目标位置PD、独立高度PD、闭合速度控制CVC、目标加速度补偿、风真值补偿、近距切换或神经网络。所有方法经过原代码相同的速度动作映射、5m/s²反馈加速度限制、40°倾角、执行滞后、随机动力学和20ms/1ms策略/物理步。独立高度保持或CVC可作为后续增强基线，但应另行标注。

公式参考：[Real-Time Visual Tracking of Moving Targets Using a Low-Cost Unmanned Aerial Vehicle with a 3-Axis Stabilized Gimbal System](https://www.mdpi.com/2076-3417/10/15/5064)，式64、67、69。制导律库仅依赖相对状态和本机速度，不依赖仿真器。

## 比较方法与信息范围

| 方法 | 实现 | 用途 |
| --- | --- | --- |
| student | 冻结当前`last_accepted.pt`，保留28D输入和原时序参考规划 | 当前学习策略的完整流程 |
| route_pd | 原`env.teacher(compensate=False)`，跟踪原时序参考 | 原课程传统基线，不读取真实风/阻力 |
| goal_pd | 直接航点PD，Kp=1.15、Kd=1.85 | 与PN使用相同目标相对状态的传统反馈基线 |
| ppn_3/4/5 | PN角速率积分＋恒速速度参考 | N=3、4、5的纯制导基线 |
| ppn_acceleration_3 | PPN横向加速度＋本机速率保持 | 直接加速度接法的单列诊断组 |

目标航点在reset时已知。PN和goal_pd使用同一延迟本机位置/速度样本，不读取实际飞行状态、风、阻力、质量、未来动态目标轨迹。route_pd和student保留由已知静态航点生成的时序参考线。学生网络输入不会被临时替换为远距离目标误差，以免把未经训练的新输入语义当作已有模型的公平测试。

因此，这既包含PN与直接航点PD的同状态对照，也包含它们与原“参考规划＋控制”流程的系统比较。共有传感信息和执行限制不代表各方法的表示、规划或计算结构完全相同。轨迹日志和指标可读取真值，但真值不反馈给PN控制器。

本版本明确拒绝将移动参考轨迹末点作为动态目标，以防未来轨迹泄露。动态目标首达须另建同时公开当前目标估计状态的协议。

## 两份配置

- `configs/cooperative_ablations/18_fixed_waypoint_pn.json`：原课程原始初始状态。
- `configs/cooperative_ablations/18_fixed_waypoint_pn_aligned.json`：仅将所有方法的初始偏航统一设置为目标方向两侧随机±15°。保留原初始位置、速度、倾角、风、延迟和动力学，用于检查初始朝向敏感性。它是单列的启动条件消融，不与原始条件混算。

两份配置均覆盖近距静风、中距静风、远距静风、远距中风、远距延迟、远距风与延迟6关，45–360m，原45/85/145秒时限。

| split | 环境种子 | 每种子回合 | 每关每方法 | 全6关7方法 |
| --- | --- | --- | --- | --- |
| pilot | 409801 | 8 | 8 | 336 |
| development | 409801、409802 | 32 | 64 | 2688 |
| holdout | 410001–410008 | 32 | 256 | 10752 |

pilot是开发冒烟，不是独立终验。各split的batch大小不同，不能把pilot同一个slot的回合当作development里的同一条轨迹。开发和留出种子相互独立，并与原课程训练/验收种子分开。

## 服务器运行

切换到包含本实验的分支后，在仓库根目录运行：

```bash
python -m pip install -e '.[pn]'
python -m unittest discover -s tests -p test_proportional_navigation.py -v

# 若训练还在继续，先复制一次检查点，后续分片共同读取这个冻结副本。
mkdir -p runs/course18_inputs
cp runs/course14_tilt40_seed71/seed_71/last_accepted.pt runs/course18_inputs/student_frozen.pt
PN_CHECKPOINT=runs/course18_inputs/student_frozen.pt

# 快速验证接入，可同时导出slot 0的轨迹。
python scripts/run_cooperative_pn_comparison.py run \
  --source "$PN_CHECKPOINT" \
  --split pilot --trace-slot 0 \
  --out runs/course18_pn_native_pilot

# 开发组，所有六关和七方法。
python scripts/run_cooperative_pn_comparison.py run \
  --source "$PN_CHECKPOINT" \
  --split development \
  --out runs/course18_pn_native_dev

# 朝向消融：相同模型、相同场景种子，输出单列。
python scripts/run_cooperative_pn_comparison.py run \
  --source "$PN_CHECKPOINT" \
  --experiment configs/cooperative_ablations/18_fixed_waypoint_pn_aligned.json \
  --split development \
  --out runs/course18_pn_aligned_dev
```

将`PN_CHECKPOINT`改为实际检查点路径。本轮31关检查点匹配默认原52关40°YAML。若换为59关配置训练出的检查点，追加对应的`--config configs/cooperative_flight_curriculum_v2_3km_30mps_tilt40_randomized59.yaml`，且检查点中的配置哈希必须匹配。

先看development并冻结N和实验选择，再运行holdout。脚本不会自动选出留出集上最好的N。三种N都预先注册，留出报告保留全部结果。

### 按CPU核心并行终验

当前动力学仍在CPU执行。PN和PD无需CUDA；小型冻结网络逐步推理也留在CPU，GPU可以继续训练。并行单位为“关卡×环境种子”，同一任务的所有方法始终配对运行。建议工作进程数不超过可用物理核心；若同时训练，为训练采样预留CPU核心。

下面是8个工作进程的Bash示例。每进程内Torch固定单线程，检查子进程退出码后才汇总：

```bash
set -euo pipefail
PN_CHECKPOINT=runs/course18_inputs/student_frozen.pt
PN_OUT=runs/course18_pn_native_holdout
mkdir -p "$PN_OUT/logs"
pn_pids=()
for pn_shard in $(seq 1 8); do
  python -u scripts/run_cooperative_pn_comparison.py run \
    --source "$PN_CHECKPOINT" --split holdout \
    --shard "$pn_shard/8" --out "$PN_OUT" \
    > "$PN_OUT/logs/shard_$pn_shard.log" 2>&1 &
  pn_pids+=("$!")
done
pn_failed=0
for pn_pid in "${pn_pids[@]}"; do
  wait "$pn_pid" || pn_failed=1
done
if [ "$pn_failed" -ne 0 ]; then
  echo 'Some PN evaluation shards failed; inspect logs and rerun those shards.' >&2
  exit 1
fi
python scripts/run_cooperative_pn_comparison.py summarize \
  --source "$PN_CHECKPOINT" --split holdout --out "$PN_OUT"
```

朝向消融的holdout使用另一个输出目录，并在run和summarize命令上均追加相同的`--experiment ...18_fixed_waypoint_pn_aligned.json`。

同命令重复运行会复用完整已保存的“关卡×种子”结果。代码、模型、继承配置、方法集合、split、轨迹采样选项或batch大小变化会拒绝复用，请新建输出目录。不同分片要使用相同模型、选项和同一套代码；不要同时启动重复的分片编号。

可用`--level rendezvous_far_joint`或`--method ppn_3`缩小一次实验的范围，但这也是独立报告，不能混进方法/关卡不同的正式报告。

## 如何判断结果

主要输出是`summary_pilot.json`、`summary_development.json`或`summary_holdout.json`。原始配对回合位于`rounds/<level>/<seed>.json`。

- 成功数/回合数及条件于该冻结模型的Wilson区间。
- 成功回合首达时间中位数，以及将失败计为原时限的平均首达时间。
- 首达时实际速度。原成功定义只要求首入1m，不要求停车或低相对速度。
- 与学生、goal_pd及route_pd配对的恢复、退步及共同成功回合时间差。
- 边界退出、安全终止、最小目标距离、动作饱和、实际速度和加速度平方积分。
- 有效配对需要模型/代码/配置哈希一致，以及所有方法的初态、风、延迟和动力学哈希一致。

速度、倾角和加速度代价在20ms策略步采样，不代表1ms峰值。轨迹中的`active_before_step=false`表示该槽位已经终止，后续被动运动不应当作成功后的持续跟踪。

先比较成功率，再结合失败计入时间和终端速度看效率。不能只比较PN少数成功回合的时间中位数，也不能把PD或PN表现不佳直接当成学习方法优越的证明。原始初始朝向和朝向消融应分别报告。新基线默认增益并非充分优化后的最强传统控制器；本实验用于可复现诊断与建立后续基线。

这套评估可以验证当前冻结学生在静态目标接近子任务上的可行性，以及相对传统制导/控制的差异。它不证明59关最终通过、30m/s动态交会、真实感知闭环或多训练种子泛化。
