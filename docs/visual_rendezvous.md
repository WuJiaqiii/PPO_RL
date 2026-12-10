# 视觉检测交会（CTBR）

本实验把 Course 19 的固定/运动目标交会任务改成**只用单目检测特征**的视觉交会。飞行器仍是原归档仿真器的 1 kHz 动力学；Actor 输出四通道 CTBR；Critic 读取特权真值。目标真实位置/速度只进入奖励和 Critic，不进入 Actor。

## 任务

课程来自原 `fixed_rendezvous` 的 6 关和 `moving_rendezvous` 的 6 关，共 12 关：

- 固定目标：近/中/远、阵风、观测延迟、联合扰动；
- 运动目标：直线/变速/曲线、10 m/s、20 m/s 风延迟、随机峰值 30 m/s。

成功定义沿用原交会任务：首次进入目标 1 m 捕获球且未触发越界、间距或包线停止。奖励使用真实目标距离、速度、势能、时间、失败处罚和 CTBR 平滑项；这些是 reward-only 信息。

## Actor 观测（32 维）

| 分量 | 维数 |
|---|---:|
| 延迟自身速度（机体系） | 3 |
| 机体角速率 | 3 |
| 推力 / 悬停推力 | 1 |
| 欧拉角（roll, pitch, yaw） | 3 |
| 最近 3 帧检测特征 `[u/fx, v/fy, 目标角尺寸, valid]` | 12 |
| 剩余时间比例 | 1 |
| 观测延迟年龄 | 1 |
| 固定/运动任务 one-hot | 2 |
| 捕获半径 / 10 | 1 |
| 上一条 CTBR 指令 | 4 |
| 已知目标尺寸 / 2 | 1 |

Actor **不读取**目标真实位置、目标真实速度、参考航线、自身绝对位置或未来轨迹。检测特征由虚拟前视相机从真实相对位置投影得到，叠加像素噪声与随机丢帧；目标类尺寸已知，因此角尺寸可作为距离线索。

## Critic 观测（48 维，特权）

Critic 读取：真实目标相对位置与速度、自身位置/速度/旋转/角速率/推力、风、阻力系数、角速率/推力时间常数、质量比、上一条 CTBR、剩余时间、任务 one-hot、捕获半径、当前检测、延迟自身速度、目标尺寸。Critic 不进入动作路径。

## 动作与动力学

Actor 输出 4 维归一化 CTBR：

- `action[0]`：推力，`hover + thrust_delta * a0`；
- `action[1:4]`：机体角速率，乘 `rate_xy/rate_yaw`；
- 4 维均裁剪到 `[-1, 1]`。

`pursuit_rl/curriculum/visual_rendezvous.py` 的 `_step_ctbr` 直接调用归档环境的 `plant._pursuer_step`，保留原 1 kHz 积分、姿态、推力、空气阻力、风、观测延迟、边界、间距和安全包线。它替代的是原 `CourseBatch.step` 中“三轴速度 → CTBR”的映射，不是物理模型。

## 检测与初始条件

- 相机：640×480，fx=fy=420，主点 (320, 240)，前视沿机体 x 轴；
- 目标角尺寸 = `target_size_m / depth`，默认目标尺寸 2 m；
- 噪声默认 1 px，丢帧默认 2%，检测越界或目标在相机后方为 invalid；
- 初始化时机体偏航对准目标方位角，使前视相机在首帧可见；这是一项初始条件，不是 Actor 输入。真实部署若没有云台，需要另做搜索/扫描策略。

## 教师与基线

- 默认 `teacher.visual: true`：DAgger 标签来自**图像空间 PD**（`visual_pd`），只使用检测特征与延迟自身状态，不使用真实目标。
- `teacher.visual: false`：使用原 `goal_pd` 真实目标 PD 作为特权教师，只建议用于消融/对照。
- 评估默认比较：
  - `student`：视觉 Actor；
  - `visual_pd`：可部署的图像 PD 基线；
  - `goal_pd`：读取真实目标的特权 PD 上界。
- `goal_pd` 与 `student` 的差距包含“是否知道目标真实位置”的信息差，不能把它当作同信息条件下的公平基线。

## 训练

每关每轮：混合策略采集 `visual_pd` 标签 → 独立 Adam 拟合 Actor → 当前策略重新采样 PPO → 开发集门控。PPO 使用不对称 buffer：Actor 32 维、Critic 48 维、动作 4 维；终端/采样边界沿用主分支的 GAE 处理。

```bash
python scripts/run_visual_rendezvous.py validate \
  --experiment configs/visual_rendezvous/20_visual_ctbr_12.yaml

python scripts/run_visual_rendezvous.py smoke \
  --device cpu --seed 71 --out runs/visual_rendezvous_smoke

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py train \
  --experiment configs/visual_rendezvous/20_visual_ctbr_12.yaml \
  --seed 71 --device cuda --out runs/visual_rendezvous/seed_71

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py evaluate \
  --experiment configs/visual_rendezvous/20_visual_ctbr_12.yaml \
  --checkpoint runs/visual_rendezvous/seed_71/last_accepted.pt \
  --split holdout --device cuda --out runs/visual_rendezvous/seed_71/evaluation
```

`run.sh visual-rendezvous ...` 是同一入口的包装。`last.pt` 是最近训练状态，`last_accepted.pt` 是最后一次通过课程的权重；`--resume` 使用原参数和输出目录续训。

## 评估口径

- `development` split 使用训练模板/开发种子，`holdout` split 使用独立种子；视觉任务没有额外的 holdout 模板，只有种子分离。
- 每个方法用相同 `(seed, slot)` 配对；记录初始场景哈希。
- `comparison.json` 包含逐课程、逐任务、配对胜负和 `missing`；逐回合 JSON 在 `rounds/<course>/<seed>.json`。
- `student` 使用确定性 Actor 均值；`visual_pd`/`goal_pd` 为确定性控制器。

## v2 训练修正（16 关，2026-12）

原 `20_visual_ctbr_12.yaml` 保留为失败基线。新的推荐入口是：

- 配置：[`configs/visual_rendezvous/21_visual_ctbr_16.yaml`](../configs/visual_rendezvous/21_visual_ctbr_16.yaml)
- 课程：[`configs/visual_rendezvous/curriculum_vr16.yaml`](../configs/visual_rendezvous/curriculum_vr16.yaml)

课程由 12 关扩展为 16 关：

- 固定目标 8 关：在原 near/medium/far 之间增加 `near_medium`（80–140 m / 60 s）和 `medium_far`（180–280 m / 110 s）；
- 运动目标 8 关：在原 2–3、10、20、30 m/s 之间增加 5 m/s 和 15 m/s 直线目标。

训练流程变化：

1. **每关先 BC，再 PPO**：每关先跑最多 3 轮纯教师 DAgger/BC，达到 `bc_target_success` 后提前结束 BC；然后进入常规 DAgger+PPO。
2. **DAgger 教师下限**：`beta = max(0.15, 0.85^round)`，不再衰减到 0。
3. **BC 辅助损失**：PPO actor loss 中加入 `bc_aux_weight=0.1` 的教师动作 MSE，样本来自 DAgger replay。
4. **Critic 预训练**：每关先用 `visual_pd` 教师 rollout 的 Monte-Carlo return 预训练 Critic（16 回合 / 200 updates）。
5. **失败惩罚 cap**：`failure_remaining_cap_s=20`，最坏失败从数百降到约 -40。
6. **奖励缩放**：`reward_scale=0.1`，成功 3、失败约 -4 量级。
7. **观测归一化**：`visual.normalize_observations=true`，对 Actor 速度/角速率/欧拉角和 Critic 特权状态做固定物理尺度归一化。
8. **PPO 更新强度与探索**：`actor_lr=1e-5`、`epochs=2`、`rollout_steps=1024`、`ent_coef=0.002`。

运行方式（必须使用新的输出目录）：

```bash
python scripts/run_visual_rendezvous.py validate \
  --experiment configs/visual_rendezvous/21_visual_ctbr_16.yaml

python scripts/run_visual_rendezvous.py smoke \
  --experiment configs/visual_rendezvous/21_visual_ctbr_16.yaml \
  --device cpu --out runs/vr_v2_smoke

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py train \
  --experiment configs/visual_rendezvous/21_visual_ctbr_16.yaml \
  --seed 71 --device cuda --out runs/visual_rendezvous_v2/seed_71

CUDA_VISIBLE_DEVICES=0 python -u scripts/run_visual_rendezvous.py evaluate \
  --experiment configs/visual_rendezvous/21_visual_ctbr_16.yaml \
  --checkpoint runs/visual_rendezvous_v2/seed_71/last_accepted.pt \
  --split holdout --device cuda \
  --out runs/visual_rendezvous_v2/seed_71/evaluation
```

本次没有修改旧课保留策略（`retention_envs`、rollback、KL anchor 等），先验证 BC/PPO/奖励/归一化/课程修正是否有效；旧课问题留待下一轮。

## 限制

- 这是**检测特征交会**，不是图像端到端 RL；没有 CNN，也没有闭环真实检测器。
- 目标尺寸已知且固定；真实目标尺寸变化会破坏角尺寸测距，需要目标分类/尺寸估计。
- 相机固定前视；初始偏航对准目标。没有云台、滚动快门、相机外参误差或真实图像渲染。
- 检测使用当前真实相对位置投影；自身位置/速度有原环境延迟，但目标检测没有再额外加一帧延迟。
- 奖励、成功判定和 Critic 使用仿真真值；只有 Actor/`visual_pd` 是视觉信息受限的。
