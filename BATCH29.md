# Batch29：AirLib 高速固定翼首次进入捕获

Branch：`experiment/b29-fixedwing-capture`。

这是 Batch28 之外的**独立固定翼基准**，不改变 Batch28 高速四旋翼和原先的 8 m/s 拍摄任务。目标是按用户选择建立一套 AirLib 固定翼模型：T/W≈2.0，目标 100 m/s，追踪机从 100 m/s 起步并向 125 m/s 加速，场地 10 km，保持 1 m 球首次进入任务。

## 车辆与任务设定

### AirLib 固定翼模型

新增 C++ 固定翼 6-DOF 机体，直接接入 AirLib `FastPhysicsEngine`：

| 参数 | 值 |
|---|---:|
| 质量 | 1.0 kg |
| 推重比 T/W | 2.0（最大推力 19.62 N） |
| 机翼面积 | 0.02 m² |
| 展弦比 / Oswald | 5 / 0.8 |
| CL0 / CLα / CLmax | 0.05 / 3.5 / 1.2 |
| CD0 | 0.025 |
| 失速迎角 | 约 17° |
| 控制频率 | 50 Hz |
| 内部物理步长 | 1 ms |
| 指令 | 油门 + 机身滚转/俯仰/偏航角速率 |

固定翼的升力/阻力由机身速度、迎角和侧滑计算，油门推力沿机体 X 轴；姿态由角速率内环和 20/s 的力矩反馈驱动。模型没有独立的副翼/升降舵/方向舵气动系数，是用于算法研究的高速固定翼简化模型，不是实机标定模型。

### 目标与初始条件

- 目标速度：100 m/s，流线型固定翼目标；从零时刻开始已经是空中巡航速度。
- 追踪机：100 m/s 初始速度，速度上限 125 m/s；实测峰值约 124.8 m/s。
- 目标运动族：`retain / surge / turns / climb / mixed`。
- 场地：10 km × 10 km × 500 m。
- 起始模式：`start_modes: [matched]`；不再使用固定翼无法实现的静止起步。
- 视觉：0.25 px 中心抖动，目标 0.3 m，1920×1080，focal 960。
- 任务：1 m 球首次连续进入；不是持续速度/位置匹配。

### 控制与训练

- 固定翼基线控制器：速度/推力、航向/横向加速度到滚转、爬升/下降、俯仰，固定翼比例自动驾驶。
- PPO：在基线动作上叠加残差，残差加到油门和三个角速率通道。
- 当前 `configs/capture_fixedwing.yaml` 的训练日程为 2 轮 × 4 个 chunk = **8 次 PPO 更新**，是第一阶段 smoke 实验，不是 96 次的大训练。

## 第一轮实验结果（8 次 PPO 更新）

远程运行：

```text
runs/b29_fw_ppo/all/
```

测试：2 个测试种子 × 5 类目标 × 3 组深度/观测条件 × 1 个 matched 起步 = 30 个唯一回合；固定翼不再有 rest/matched 重复行。

| 模型 | 捕获 | 捕获率 | 中位捕获时间 | 峰值速度 | 峰值倾角 |
|---|---:|---:|---:|---:|---:|
| fixed（未加 PPO） | 8/30 | 26.7% | 7.32 s | 124.82 m/s | 59.74° |
| best（验证选模） | 11/30 | 36.7% | 10.64 s | 124.82 m/s | 59.74° |
| last（8 次更新后） | 7/30 | 23.3% | 7.34 s | 124.83 m/s | 59.75° |

验证选择的最佳更新为第 **4** 次。8 次更新后 `last` 反而下降，说明当前奖励/控制仍有终端过训练问题。

### 按目标族（30 回合中的 6 回合/族）

| 目标族 | fixed | best |
|---|---:|---:|
| retain | 4/6 | 5/6 |
| surge | 0/6 | 2/6 |
| turns | 2/6 | 1/6 |
| climb | 2/6 | 3/6 |
| mixed | 0/6 | 0/6 |

### 失败类型

所有失败均为 `visibility`；没有超速（`over_cases=0`）、倾角越界、速度或捕获半径失败。1 m 球在 100 m/s 目标/125 m/s 追踪下对终端视线保持和航迹控制非常敏感，`mixed` 和 `turns` 仍是主要瓶颈。

## 结论

1. **AirLib 固定翼模型在仿真中达到了目标速度范围**：目标 100 m/s，追踪机峰值约 124.8 m/s，T/W=2.0；10 km 场地和 60 s 任务窗口可容纳该任务。
2. **1 m 首次进入在 100/125 m/s 下仍不够稳健**：固定翼基线只有 8/30，8 次 PPO 的 best 为 11/30。与 Batch28 的 50 m/s 四旋翼 180/180 不可直接比较。
3. **当前固定翼不是实机模型**：升力/阻力、推力和姿态是简化气动模型，没有真实舵面/螺旋桨前进比/结构限制；不能据此声称真实固定翼能达到 125 m/s。真实平台需要单独设计和风洞/飞行验证。
4. **后续重点应是终端制导和视线保持**，而不是直接拉长 PPO 训练。建议先改善终端速度匹配、侧向/垂直误差和滚转限制，再做大训练。

## 复现命令

远程目录仍为：

```bash
cd /media/kaneki/5490675f-8f6a-4932-bae3-f457edde3ca0/wujiaqi/UAV_RF/code-dsh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate airsim
git pull --ff-only

python -u batch30.py all \
  --variant e1_pd \
  --backend airlib \
  --config configs/capture_fixedwing.yaml \
  --out runs/b29_legacy \
  --seeds 429101 429102
```

注意当前 B29 只在 AirLib 后端提供固定翼；Torch 后端没有固定翼机体，不应直接使用 `--backend torch`。8 次更新是第一阶段 smoke；正式大训练应在终端控制器改善后再进行。

## 代码与测试

- `native/airlib.cpp`：`FixedWing` 6-DOF 气动模型、`FixedWingFleet` C API。
- `follow/airlib.py`：`FixedWingFleet` Python bridge。
- `follow/fixedwing_motion.py`：100 m/s 目标轨迹。
- `follow/capture.py`：`FixedWingCaptureFlight` 固定翼自动驾驶、升力配平和横向加速度滚转。
- `follow/scene.py`：`start_modes` 与固定翼 AirLib 选择。
- `configs/capture_fixedwing.yaml`：固定翼配置。
- 测试：`python -m unittest discover -s tests -q`；远程构建 AirLib 后当前测试全部通过。
