# Batch35：25 cm 捕获球、干扰稳定性、模块化与大批量测试

版本：35.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（统一分支，未新建）

## 1. 本轮目标

在 B33/B34 的 1 m 捕获基础上：

1. 将成功球半径从 **1.0 m** 缩小到 **0.25 m**；
2. 引入可复现的干扰：**气动 gust/侧风、控制执行器延迟、图像噪声、云台性能退化、初始速度/目标速度变化**；
3. 用 **20 个种子 × 8 个条件 = 2400 回合** 做稳定性大批量测试；
4. 整理算法结构，把制导/云台从大控制器中拆成独立模块；
5. 对 25 cm 场景重新验证并可视化。

## 2. 25 cm 捕获的两种定义

25 cm 已经不是简单的“near miss”问题。本轮明确区分两个指标：

### 2.1 几何进入（B35 主任务）

- 追踪机与目标的连续线段在 0.25 m 内；
- 不要求捕获瞬间目标仍在图像里；
- 对应 `capture.require_visible: false`。

### 2.2 可见进入

- 除 0.25 m 入场外，还要求捕获瞬间目标可见；
- 对应 `capture.require_visible: true`。

**重要结论：在现有尾追 + 78° pan 云台设置下，25 cm 可见进入极难；即使放宽到 ±180°/±90° 云台仍为 0。** 25 cm 几何进入会发生在追踪机越过目标之后，此时目标进入后半球，尾追相机看不到。B35 的 25 cm 主指标是几何进入；可见进入作为独立指标保留，不混在一起。

## 3. B35 算法

B35 配置：`configs/capture_fixedwing_b35.yaml`。

相对 B33 的变化：

```yaml
capture:
  radius_m: 0.25
  require_visible: false
  guidance: pn
  pn_gain: 1.5
```

- 25 cm/小半径要求下，**3D PN + pn_gain=1.5** 优于带目标加速度项的 APN；
- 早期减速仍保持 100 m / +8 m/s；
- 云台仍为 fast servo + feedforward；
- 1 m 任务 B33（APN）保持不变。

### 3.1 5 种子筛选

| 25 cm 几何配置 | 5 种子捕获 |
|---|---:|
| B33 APN（同几何/无可见终止） | 56/75（74.7%） |
| B35 PN1.0 | 58/75（77.3%） |
| B35 PN1.5 | **66/75（88.0%）** |
| B35 PN1.5 + margin11 | 66/75 |
| B35 PN1.75 | 66/75 |

PN1.5 是本轮 25 cm 几何的推荐配置；继续加 gain/margin 没有增益。

## 4. 25 cm 大批量结果

### 4.1 名义 B35：20 个种子

```text
20 seeds × 5 families × 3 depths = 300 episodes
```

> **240 / 300 = 80.0%**，中位捕获时间 8.57 s。

这比 5 种子筛选的 88.0% 低，说明 25 cm 任务对种子/场景很敏感，不能用 5 种子的小样本过度乐观。

### 4.2 可见进入

```text
B35 25 cm require_visible=true, 5 seeds
```

> **0 / 75**。  

原因不是几何上够不到，而是几何进入发生在目标越过后；此时目标在机尾方向，尾追云台/相机看不到。即使将云台放宽到 ±180°/±90° 仍为 0，说明当前尾追端到端设计无法同时满足“0.25 m 几何入场 + 可见”。

### 4.3 1 m 主任务不退化

B33 1 m 主任务仍保持 **150/150（100%，10 种子）**；本轮 25 cm 工作没有改动 1 m 配置。

## 5. 干扰与稳定性大批量测试

B35 25 cm 几何，20 个种子，每个条件 300 回合。干扰由 `disturbance` 和相机/云台配置注入：

| 条件 | 捕获 | 成功率 | 中位捕获 |
|---|---:|---:|---:|
| nominal | 240/300 | 80.0% | 8.57 s |
| actuator delay 1 step (20 ms) | 184/300 | 61.3% | 8.48 s |
| actuator delay 2 steps (40 ms) | 89/300 | 29.7% | 8.30 s |
| gust / wind 10 m/s scale | 224/300 | 74.7% | 8.62 s |
| image noise 1.0 px | 199/300 | 66.3% | 8.46 s |
| low-performance gimbal (90°/s, 300°/s², gain6) | 240/300 | 80.0% | 8.57 s |
| initial speed 120 m/s | 212/300 | 70.7% | 7.65 s |
| target speed 110 m/s | 212/300 | 70.7% | 16.44 s |
| **合计** | **1600/2400** | **66.7%** | — |

结论：

- **执行器延迟是最敏感的干扰**：40 ms 使 25 cm 几何成功率从 80% 降到 29.7%；
- **图像噪声 1 px** 从 80% 降到 66.3%；
- **25 cm 对初始速度/目标速度敏感**：120/110 都降到 70.7%；
- gust/侧风仍有 74.7%；
- 低性能云台在几何指标下不明显（因为捕获后目标已不可见）；相机可见性指标下云台退化仍重要。

## 6. 干扰/复杂条件接口

新增配置：

```yaml
disturbance:
  actuator_delay_steps: 0        # 0..3，控制指令环形延迟
  gust_amp: 0.0                  # 与 wind_mps 配合的 gust 幅度
  wind_phase_deg: 0.0
```

并支持：

- `wind_mps`：侧风/噪声尺度；
- `center_sigma_px`：图像中心噪声；
- `world.camera.gimbal_servo_*`：云台速率/加速度/增益退化；
- `campaign.target_speed_mps`、`initial_speed_mps`、`initial_attitude_deg`、`initial_offset_scale`；
- `capture.require_visible`：几何 vs 可见捕获定义；
- `capture.radius_m`：捕获球半径。

`validate.py` 的 `stability` suite 可直接复现以上测试。

## 7. 算法结构整理

将主控制器中的纯算法拆分：

- `follow/guidance.py`：
  - `body_los`：目标机体系 LOS 角度；
  - `los_terms`：3D LOS/PN/APN 项；
  - `vertical_pn`：垂直 PN；
  - `approach_speed_limit`：早期减速/闭合 taper。
- `follow/gimbal.py`：
  - `desired_angles`：pan/tilt 目标角；
  - `servo_step`：带速率/加速度限位和角速度前馈的伺服更新。
- `follow/scene.py`：场景/相机/干扰；
- `follow/capture.py`：捕获任务与固定翼控制；
- `follow/visualize.py`：记录/渲染；
- `validate.py`：验证；
- `ALGORITHM.md`：完整结构说明。

拆分后 B33 1 m 和 B35 25 cm 单种子行为保持一致。

## 8. 25 cm 可视化

新增 25 cm 示例：

```text
visuals/b35_25cm/
```

示例回合：B35，seed 429101，turns，ideal150：

- 捕获时间 8.26 s；
- 最小距离 0.201 m；
- 最大比力约 4.76 g；
- 峰值倾角 48.5°；
- 可见比例 99.76%，但捕获瞬间处于几何入场/目标后半球；
- 3D 相对图中的捕获球半径为 **0.25 m**。

## 9. 复现命令

```bash
# B35 25 cm 名义 / 稳定性
python -u validate.py --config configs/capture_fixedwing_b35.yaml \
  --variant b33_best --suite stability \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b35_stability

# 25 cm 可见进入
python -u validate.py --config configs/capture_fixedwing_b35.yaml \
  --variant b33_best --suite visibility \
  --seeds 429101 429102 429103 429104 429105 --out runs/b35_visibility

# 25 cm 可视化
python -u visualize.py --config configs/capture_fixedwing_b35.yaml \
  --variant b33_best --seed 429101 --family turns --profile ideal --depth 150 \
  --out runs/b35_visuals/turns_ideal150_25cm
```

## 10. 当前结论与下一步

**已达成：**

- 25 cm 几何捕获从 APN 的 56/75 提升到 PN1.5 的 66/75（5 种子），大规模名义 240/300（80%）；
- 建立了延迟/gust/噪声/云台退化/速度变化的 20 种子大batch；
- 算法结构已拆成 guidance/gimbal/场景/捕获/可视化模块；
- 1 m B33 主任务保持 100%。

**未达成/关键风险：**

- 25 cm **可见**入球：0/75；尾追几何入场发生在目标越过后，当前相机/云台看不到；
- 25 cm 几何 95% 未达到，名义 80%，干扰下更低；
- 执行器延迟 40 ms 下仅 29.7%；
- 过载峰值/结构限制尚无；
- 25 cm 场景不能再用 PPO 掩盖末端几何问题，必须先解决可见性和延迟补偿。

下一步优先级：

1. **延迟预测/补偿**（控制指令 20/40 ms；目标状态延迟）；
2. **保持目标在前的末端几何**：不越过目标同时进入 0.25 m 球（速度匹配/前置捕获角）；
3. **可见 25 cm** 需要 360° 传感器或后向相机/双相机；
4. 初始 120 m/s、目标 110 m/s 的 25 cm 速度自适应；
5. 结构载荷限制与过载包线。
