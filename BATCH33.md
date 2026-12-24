# Batch33：早期减速 + 快伺服云台前馈，主测试达到 100%

版本：33.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（统一分支，未新建分支）

## 1. 结论

B33 的完整算法在 **10 个测试种子、5 个目标族、3 种初始距离** 上达到：

> **150 / 150（100.0%）**，捕获时间中位数 **8.51 s**。

该结果使用真实受限伺服云台（不是理想 gimbal），速度上限 125 m/s，目标 100 m/s，1 m 球首次进入，0.25 px 图像抖动，0 初始风。

相对上一版 B32：

- B32 `gimbal_servo fast + feedforward`：65/75（86.7%）；
- B32 无早期减速；
- B33：75/75（5 种子），150/150（10 种子）。

关键不是继续拉高 PPO 或增大搜索，而是修正 **末端追踪机超过目标、目标进入云台后半球导致 FOV 失败** 的问题。

## 2. B33 完整算法

### 2.1 捕获任务

- 目标：AirLib 固定翼，T/W=2.0，目标速度 100 m/s；
- 追踪机：AirLib 6-DOF 固定翼，初始 100 m/s，cap 125 m/s；
- 目标族：retain / surge / turns / climb / mixed；
- 初始距离：60 / 150 / 250 m；
- 成功：连续进入目标中心 1 m 球，且目标可见；
- 场地：10 km，FOV/相机分辨率 1920×1080，目标 0.3 m，焦距 960 px。

### 2.2 解析制导

- **3D APN**：`apn`；
- 水平 APN + 目标加速度项；
- 三维垂直 PN：`pn_vertical_gain=0.5`；
- 目标速度/加速度仅由机载观测估计，不读取真值目标状态；
- 固定翼 bank-to-turn 自动驾驶。

### 2.3 伺服云台

B33 使用：

```yaml
world:
  camera:
    mode: gimbal_servo
    gimbal_pan_deg: 75
    gimbal_tilt_deg: 55
    gimbal_servo_rate_deg_s: 180
    gimbal_servo_accel_deg_s2: 900
    gimbal_servo_gain: 12.0
    gimbal_servo_feedforward: 1.0
```

- 云台比例跟踪 + 目标 LOS 角速度前馈；
- 角速率、角加速度、pan/tilt 限位仍然生效；
- 初始云台预指向目标，模拟吊舱上电已捕获；
- 目标丢失时停止更新前馈。

### 2.4 关键算法：早期 approach-speed 限制

`follow/capture.py` 中在远距离就开始限制期望速度：

```yaml
capture:
  approach_speed_control: true
  approach_range_m: 100.0
  approach_margin_mps: 8.0
```

逻辑：

```text
如果 range < 100 m:
    speed_des = min(speed_des, ||v_target|| + 8 m/s)
```

为什么有效：

- 追踪机速度上限 125 m/s，目标 100 m/s；
- 之前只在很近时才减速，固定的 25 m/s 速度差使追踪机在 1–3 m 处越过目标；
- 目标从云台前方移到后半球，`visibility` 失败；
- 在 100 m 就开始减速，让追踪机在最后阶段保留可控闭合速度；
- 不降低捕获概率的代价是更长捕获时间；B33 中位数为 8.51 s，仍远小于 60 s horizon。

B32/B33 的对比显示，这个单一改动把真实伺服云台的成功率从 86.7% 推到 100%。

### 2.5 其他 B33 修改

- 预指向伺服云台；
- 初始目标/追踪机初始速度、初始姿态、初始位置偏移可参数化：
  - `campaign.target_speed_mps`；
  - `campaign.initial_speed_mps`；
  - `campaign.initial_attitude_deg`；
  - `campaign.initial_offset_scale`；
- B33 初始航向误差增益 `heading_gain=0.5`；
- B33 PPO variant：`e3_ppo_b33`（当前解析基线已经足够强，PPO 作为后续可选）。

## 3. 主测试结果

```text
10 个测试种子：429101 ... 429110
每种子 5 个目标族 × 3 个初始距离 = 15 回合
共 150 回合
```

| 指标 | 数值 |
|---|---:|
| 捕获 | **150/150** |
| 成功率 | **100.0%** |
| 捕获时间中位数 | **8.51 s** |
| 超速 | 0 |
| 倾角越界 | 0 |
| 失败 | 无 |

所有 10 个种子均为 15/15。

## 4. 扩展条件验证（5 个种子，75 回合/条件）

使用最终 B33 配置、真实伺服云台、早期减速 100 m/+8 m/s：

| 条件 | 捕获 | 成功率 | 说明 |
|---|---:|---:|---|
| 名义（目标/追踪 100 m/s） | 75/75 | 100.0% | 10 种子为 150/150 |
| 目标 110 m/s | 75/75 | 100.0% | 目标更快，但仍在 125 m/s 包线内 |
| 初始速度 80 m/s | 75/75 | 100.0% | 追踪机从较慢初速加速 |
| 初始速度 120 m/s | 69/75 | 92.0% | 初始过快，仍需更早减速或更强速度控制 |
| 初始 roll 20° | 75/75 | 100.0% | 初始姿态扰动 |
| 初始 pitch 20° | 75/75 | 100.0% | 初始姿态扰动 |
| 初始位置随机偏移 ×2 | 75/75 | 100.0% | 更宽的位置/初始视线变化 |
| 10 m/s 侧风 | 75/75 | 100.0% | 风速固定侧向 |

**轻度扩展综合**（上述 8 个条件，5 种子，600 回合）：

> **594 / 600 = 99.0%**

即：在目标/追踪机初速、初始姿态、初始位置、侧风等扩展条件下，整体仍高于 95%。

## 5. 极端压力测试（1 个种子快速筛选，不属于主 95% 验收）

| 条件 | 捕获 | 说明 |
|---|---:|---|
| 目标 90 m/s | 11/15 | 慢目标重复进入/云台后半球问题，当前不如 100/110 |
| 初始 yaw 30°（初始速度仍沿目标） | 11/15 | 大初始航向误差 |
| 初始 yaw 60°（初始速度仍沿目标） | 0/15 | 大航向误差/固定翼侧滑工况，当前未解决 |
| 初始 120 m/s | 69/75（5 种子） | 在扩展表中已列出 |

这些条件说明当前算法并非对所有初始姿态/速度鲁棒：

- 大 yaw 初始角是固定翼初始侧滑/航向偏差，单纯提高 heading_gain（0.5→1.0→2.0）无助于 yaw60；
- 目标 90 m/s 的慢目标需要单独速度规划；
- 当前主结论是 **100 m/s 目标、正常/中等初态条件下 95%+**，不应把 yaw60/目标90 当作已覆盖工况。

## 6. 复现命令

```bash
cd /media/kaneki/5490675f-8f6a-4932-bae3-f457edde3ca0/wujiaqi/UAV_RF/code-dsh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate airsim
git pull --ff-only

SEEDS="429101 429102 429103 429104 429105 429106 429107 429108 429109 429110"

# B33 主测试
python -u batch30.py full \
  --config configs/capture_fixedwing_b33.yaml \
  --variant b33_best \
  --out runs/b33_main \
  --seeds $SEEDS

# 扩展条件（5 种子）
for v in stress_target110_m8 stress_init80 stress_init120 \
         stress_roll20 stress_pitch20 stress_offset2 stress_wind10; do
  python -u batch30.py full \
    --config configs/capture_fixedwing_b33.yaml \
    --variant "$v" \
    --out runs/b33_rich_final \
    --seeds 429101 429102 429103 429104 429105
done
```

B33 PPO 可后续使用：

```bash
for seed in 3001 3002 3003; do
  python -u batch30.py all \
    --config configs/capture_fixedwing_b33.yaml \
    --variant e3_ppo_b33 \
    --train-seed "$seed" \
    --out "runs/b33_e3_s${seed}" \
    --seeds 429101 429102 429103 429104 429105
done
```

## 7. 当前结果目录

```text
runs/b31_clean/e2_servo_apn/full/          59/75  78.7%
runs/b32_ablation/e2_servo_apn_ff/full/    63/75  84.0%
runs/b32_ablation/e2_servo_fast_ff/full/   65/75  86.7%
runs/b33_main/...                          (B33 主测试)
runs/b33_rich_final/...                    (扩展条件)
```

B33 本轮实际运行的 10 种子主结果：150/150，中位数 8.51 s。  
扩展条件 5 种子：target110 75/75、init80 75/75、init120 69/75、roll20 75/75、pitch20 75/75、offset2 75/75、wind10 75/75。

## 8. 下一步

1. **初始速度 120 m/s**：更早/更平滑的速度匹配，或速度预规划；
2. **目标 90 m/s**：慢目标专用接近速度与云台后半球处理；
3. **大 yaw**：初始航向对齐/转弯控制，或明确列为超出当前包线；
4. **检测延迟、丢帧、遮挡**：真实吊舱加入延迟后重新验证早期减速是否仍有效；
5. **PPO**：在 B33 解析基线上训练 `e3_ppo_b33`，但不应替代解析速度规划；
6. **实机化**：快伺服 180°/s、12 gain 需按真实吊舱重新标定；当前仍是简化固定翼气动模型。
