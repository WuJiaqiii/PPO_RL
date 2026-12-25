# 当前算法结构与实现说明

版本：42.0.0  
主算法：**1 m：B33**（3D APN + 受限伺服云台前馈 + 早期减速 + 云台预指向）；**25 cm：B35**（3D PN + 早期减速，几何进入主任务）  
统一分支：`experiment/b30-fixedwing-guidance-ablations`

本文是当前代码的结构化说明。B34 的系统消融没有发现超过 B33 的稳定增量；B35 将捕获球缩小到 25 cm 并加入执行器延迟、gust、图像噪声和云台退化。详细的批次结果见 `BATCH33.md`、`BATCH34.md` 和 `BATCH35.md`。

---

## 1. 任务定义

- 目标：AirLib 固定翼，名义目标速度 100 m/s，5 个目标族：`retain / surge / turns / climb / mixed`；
- 追踪机：AirLib 6-DOF 固定翼，T/W = 2.0，初始匹配目标速度，速度上限 125 m/s；
- 场地：10 km 量级，起始高度约 200 m；
- 成功：追踪机**首次连续进入以目标为中心、半径 1 m 的球**，并要求该时刻目标可见；
- 相机：1920×1080，焦距 960 px，目标物理尺寸 0.3 m，0.25 px 中心抖动；
- 云台：真实受限伺服云台，pan ±75°，tilt ±55°，180°/s，900°/s²；
- 目标状态：控制器只使用图像观测与自身状态，不读取目标真值速度/位置；`diagnostics.shadow` 仅用于诊断。

## 2. 总体数据流

```text
                AirLib FixedWing 6DOF
                         │
        ┌────────────────┴────────────────┐
        │                                 │
   own state (pos/vel/rot/rate)      target true geometry
        │                                 │
        │                        camera/gimbal projection
        │                                 │
        │                     image box + visibility + jitter
        │                                 │
        │                         target-state estimator
        │                                 │
        └──────────────┬──────────────────┘
                       ▼
             guidance + speed planner
                       │
        ┌──────────────┼───────────────┐
        │              │               │
   APN / 3D PN   approach-speed cap   optional FOV/bearing
        │              │               │
        └──────────────┴───────────────┘
                       ▼
        fixed-wing outer-loop controller
        bank / pitch / throttle / yaw rate
                       │
                       ▼
              AirLib 6DOF dynamics
                       │
          gimbal servo PD + feedforward
                       │
                 next image box
```

## 3. 观测与目标状态估计

### 3.1 观测

`follow/scene.py` 的 `measure()`：

1. 由相机/云台姿态把目标位置投影到图像；
2. 输出归一化目标框 `[u, v, w, h]`；
3. 计算可见性：目标在前方、框完整位于图像内、目标像素尺寸 ≥ `min_px`；
4. 加入 `center_sigma_px` 图像中心抖动；
5. `observe()` 从图像框反算深度和前后/左右/上下误差，并饱和策略输入。

名义配置：`resolution=[1920,1080]`，`focal_px=960`，`target_m=0.3`，`center_sigma_px=0.25`。

相机模式：

- `world`：世界 +X 稳定相机（旧 B29/B31 行为）；
- `body`：机头固定相机；
- `gimbal`：理想目标跟踪云台；
- `gimbal_servo`：受限伺服云台，B33 使用。

### 3.2 目标速度/加速度估计

`FixedWingCaptureFlight.update()` 用自身速度和图像误差的差分估计目标速度：

```text
raw = own_pos - target_pos
diff = clip((raw - previous_raw) / dt, -difference_cap, difference_cap)
v_target_measured = own_velocity - diff
v_target = first_order_filter(v_target_measured, filter_tau)
a_target = first_order_filter((v_target - previous_v_target) / dt, accel_tau)
a_target = clamp(a_target, ±max_accel)
```

只使用图像误差与自身速度；目标真实状态不进入控制器。`filter_tau≈0.08 s`，`accel_tau≈0.05 s`。

## 4. 制导

### 4.1 期望速度

```text
v_des = v_target - position_gain * raw
|v_des| <= max_speed
```

当前 B33：`position_gain=0.5`，`velocity_gain=1.8`，`max_speed=125 m/s`。

### 4.2 3D APN

相对矢量、距离、相对速度和 LOS 角速度：

```text
r = target - own
R = |r|
rhat = r / R
v_rel = v_target - v_own
closing = -(v_rel · rhat)
omega = (r × v_rel) / R²

a_pn = pn_gain * closing * (omega × rhat)
a_t_perp = a_target - (a_target · rhat) rhat
a_apn = a_pn + apn_target_gain * a_t_perp
a_guid = velocity_gain * (v_des - v_own) + a_apn
```

当前 `pn_gain=1.0`，`apn_target_gain=0.5`。

垂直方向使用 3D 垂直 PN：

```text
gamma_des = gamma_v + pn_vertical_gain * atan2(-a_normal_z, g)
```

`pn_vertical_gain=0.5`。B31 的消融表明，2D APN 加垂直 PN 是有效组合；当前 APN 为 3D。

### 4.3 终端模式

代码保留 `apn_terminal`、`terminal_speed_control`，但 B31/B33 结果显示它们不如纯 APN；默认关闭。

### 4.4 早期减速（B33 的关键改动）

```yaml
capture:
  approach_speed_control: true
  approach_range_m: 100.0
  approach_margin_mps: 8.0
```

```text
if !visible: 保持上一步目标状态
if R < 100 m:
    speed_des = min(speed_des, |v_target| + 8 m/s)
```

原因：追踪机 125 m/s、目标 100 m/s，若不提前减速，追踪机在 1–3 m 处超过目标，目标进入云台后半球，最终以 `visibility` 失败。B32 的 86.7% → B33 的 100% 主要来自这一条。

### 4.5 可选探索项

以下默认关闭，B34 消融未显示稳定增益：

- `approach_closing_time_s`：接近段闭合时间递减；
- `overspeed_brake/overspeed_climb_rad`：初始超速时拉起减速；
- `bearing_gain/bearing_pitch_gain`：机身系目标方位辅助；
- `fov_assist_gain`：FOV 外侧加速度辅助；
- `apn_terminal` / `terminal_speed_control`。

## 5. 固定翼控制器

当前主循环：

- 滚转：

```text
bank_acc = atan2(a_guid_y, g)
bank_des = clamp(bank_gain * bank_acc + heading_gain * heading_error
                 + bearing_gain * bearing_error, ±max_bank)
```

- 俯仰：

```text
gamma_des = gamma_v + vertical_pn + optional terms
pitch_des = clamp(pitch_gain * gamma_des + alpha_trim, ±0.45)
```

`alpha_trim` 根据当前动压和升力配平计算，避免固定翼缓慢下沉。

- 油门：

```text
throttle = clamp(throttle_min + speed_gain * (speed_des - speed), 0, 1)
```

- 角速率回路：内环跟踪 `p_des/q_des`，`r_des` 为协调转弯。

B33：`max_bank=60°`，`bank_gain=1.2`，`pitch_gain=1.0`，`att_gain=3.0`，`heading_gain=0.5`，`speed_gain=0.1`。

## 6. 伺服云台

`gimbal_servo` 两轴跟踪：

```text
pan_des = atan2(target_body_y, target_body_x)
tilt_des = atan2(target_body_z, |target_body_xy|)

err = wrap(pan_des - pan)
rate_cmd = gain * err + feedforward * (pan_des - pan_des_prev) / dt
rate = rate_prev + clamp(rate_cmd - rate_prev, ±accel * dt)
rate = clamp(rate, ±rate_limit)
angle = clamp(angle + rate * dt, ±limit)
```

B33：

- `gimbal_servo_gain=12`；
- `gimbal_servo_feedforward=1.0`；
- `gimbal_servo_rate_deg_s=180`；
- `gimbal_servo_accel_deg_s2=900`；
- 初始云台预指向目标，模拟上电已捕获；
- 目标丢失时不再更新前馈；
- reset 时清零角度/速率/前馈状态。

## 7. 捕获判定与环境

`follow/scene.py`、`follow/capture.py`：

- 目标球半径 1 m；
- `CaptureCampaign` 连续段求交/1 m 球进入；
- 首次进入即捕获；
- 可见性失败、越界、近距离/位置误差、超速、倾角/航向包线等均为终止原因；
- 当前 B33 主测试所有失败约等于目标可见性，超速/倾角越界为 0。

## 8. 训练与 PPO

- `follow/train_capture.py`：PPO 训练/选模；
- `follow/ppo.py`：actor/critic；
- `e2_*`：解析控制基线；
- `e3_*`：在解析基线之上训练 residual PPO；
- 当前 B33 主结果由解析控制得到；
- B31 `e3_ppo_apn` 在 8 次更新内没有超过解析基线；B34 保留 `e3_ppo_b33` 作为后续训练入口，并不把 PPO 当作主算法。

## 9. 配置与变体

- 1 m 主配置：`configs/capture_fixedwing_b33.yaml`；
- 25 cm 主配置：`configs/capture_fixedwing_b35.yaml`（`guidance: pn`, `pn_gain:1.5`, `radius_m:0.25`, `require_visible:false`）；
- B36-A 配置：`configs/capture_fixedwing_b36_reacquire.yaml`（`reacquire:true`, `action` 丢失后 turn-back/SEARCH）；
- B36-B 配置：`configs/capture_fixedwing_b36_delay.yaml`（`delay_compensate:true`，20/40 ms 执行器延迟预测）；
- B37 配置：`configs/capture_fixedwing_b37.yaml`（`body_bank:true`, `bank_gain:1.8`, 25 cm 几何进入，名义 296/300）；
- B37-B 配置：`configs/capture_fixedwing_b37_delay.yaml`（B37 + 延迟预测，8 场景 1985/2400）；
- B38 配置：`configs/capture_fixedwing_b38_ppn.yaml`（`guidance:ppn`，纯 PN：无 a_vel、无目标加速度；同 body_bank/速度规划/末端判定）；
- B39 课程配置：`configs/capture_fixedwing_b37_ppo_curriculum.yaml`/`b38_ppn_ppo_curriculum.yaml`（routine→complex 3 stage，24 PPO updates，3 training seeds）；
- B40 混合域配置：`configs/capture_fixedwing_b37_ppo_mixed.yaml`/`b38_ppn_ppo_mixed.yaml`（4 stages：routine→complex→complex+noise/delay/init120→evasive+noise/delay/init120；32 updates）；
- 基础配置：`configs/capture_fixedwing.yaml`（B31/B32 兼容）；
- 批量入口：`batch30.py`；
- 主要 variants：
  - `b33_best`：当前主算法；
  - `stress_*`：目标速度/初始速度/初始姿态/初始位置/侧风；
  - `e3_ppo_b33`：B33 基线上的 PPO。

## 10. 验证

- 1 m 主测试：10 个种子、150 回合，B33 为 **150/150（100%）**；
- 1 m 扩展综合：8 个条件、5 个种子、600 回合，**594/600（99.0%）**；
- 25 cm 名义：20 个种子，B35 几何进入 **240/300（80.0%）**；
- 25 cm 可见进入：5 个种子 0/75（尾追几何入场发生在目标越过后，目标处于机尾方向）；
- 25 cm 干扰大批量：20 种子 × 8 条件，**1600/2400（66.7%）**；执行器延迟 40 ms 下仅 29.7%；
- B36-A 目标丢失重捕获：20 种子 nominal **240/300（80.0%）**，相对 B35 无增益；
- B36-B 执行器延迟补偿：20 种子 delay1 **191/300**（B35 184），delay2 **97/300**（B35 89），合计 **288/600（48.0%）** vs B35 273/600；
- B37 body-frame 滚转映射 + bank_gain1.8：20 种子 nominal **296/300（98.7%）**，25 cm 名义达到 95%；
- B37-B 8 场景 20 种子综合：**1985/2400（82.7%）**，nominal 98.7%、delay1 82.3%、delay2 40.0%、gust 90.7%、noise 84.7%、init120 77.0%、target110 89.7%；
- B38 纯 PN vs B37 augmented PN（20 种子）：routine 100% vs 99.4%，complex 64.2% vs 95.0%，合计 85.7% vs 97.7%；
- PPO（5 种子短训练）：B38 PPO 67/75 vs B38 pure PN 66/75；B37 PPO 74/75 vs B37 74/75；当前未见稳定优势；
- 初速测试（B37，5 种子）：init80 98.7%、init120 80.0%、init125 62.7%；80→100 m/s 约 1.26 s，最大加速度约 15.1 m/s²；
- B39 长课程（24 updates×3 seeds）：PPO 在 complex_hard 22.2% vs PN 23.3%、mixed_hard 5.3% vs PN 4.0%；PPN mixed_hard 29.3%（5 seeds）；PPO 无稳定超过解析法的区间；
- B39 混合困难（B37/PPN，5 seeds）：delay1 73.3/84.0、delay2 34.7/52.0、init120 80.0/90.7、mixed_combo 16.0/30.7、mixed_hard 4.0/29.3；PPN 在混合扰动下明显更鲁棒；
- B40 主动规避/退化视觉：evasive 60.0/20.0、evasive_hard 13.3/6.7、evasive_degraded 20.0/13.3（B37 PN/B38 PPN）；B37-PPO degraded 24.4%（+4.4）；这是当前唯一小优势区间；
- B41 细化：B37 PN 20-seed 的 evasive/hard 为50.0%/8.3%（5-seed 为60.0%/13.3%）；full residual 在 hard 下降、在 degraded 升；clean-trained PPO evasive_hard 7/45 vs mixed-trained 3/45；B40 evasive stage capture≈0；
- B42 场景扩展：新增 weave/break/pop 目标族、初速60/125、目标80/120、delay3、noise2、wind20、yaw30、混合 hard；B37-B 20-seed 36 条件总计 5214/8160（63.9%）；core 69.9%、stress 55.6%；
- 25 cm 可见进入仍 0/75；当前目标按几何进入。
- 极端压力：目标 90 m/s、大初始 yaw 等，当前不满 95%，见 `BATCH33.md`；
- 独立验证入口：`validate.py`，输出 Wilson CI、逐条件汇总、CSV/JSON/MD；
- 可视化入口：`visualize.py`；
- 示例产物：`visuals/turns_ideal150/`。

## 11. 可视化与验证模块

- `follow/visualize.py`：
  - 记录每个控制步的目标/自身状态、速度、推力、gimbal、相机姿态、FOV margin；
  - 3D 全轨迹 + 终端相对轨迹（1 m 球）；
  - 速度曲线（追踪机/目标/期望速度/距离）；
  - 过载曲线（比力/总过载/法向/侧向）；
  - 合成第一人称相机视频与 HUD；
  - dashboard、CSV、JSON。
- `visualize.py`：单回合 CLI；
- `validate.py`：套件验证 CLI；
- `ALGORITHM.md`：本文。

### 相机视频说明

AirLib 后端是 headless 的，不返回 Unreal/TurboPixel 图像。`camera.mp4` 是**由相机姿态、焦距、目标尺寸和云台角生成的合成第一人称投影**，画面中标注 `synthetic camera projection`。它忠实反映当前控制/云台所看到的目标位置、像素尺寸、FOV 与可见性，但不是实拍或 Unreal 渲染。

## 12. 当前算法限制

1. 目标 90 m/s、初始速度 120 m/s 的 `native 60 m`、大初始 yaw 等极端工况仍不满 95%；
2. 大 yaw 初始侧滑/航向偏差没有有效解决；
3. 相机/云台检测延迟、丢帧、遮挡、真实云台标定尚未加入；
4. 当前过载曲线显示峰值比力约 6.1 g，尚没有结构/载荷限制器；
5. 固定翼气动模型为简化 AirLib 模型，无真实舵面/结构/推进动态；
6. PPO 目前不是主算法；B34 的解析基线仍是主要方案。

## 13. 下一步

优先级建议：

1. 初始高速（120 m/s、60 m 起始）和慢目标（90 m/s）的专用速度/能量规划；
2. 大 yaw 初始航向对齐/转弯控制；
3. 相机检测延迟、丢帧、遮挡验证与预测补偿；
4. 过载限制器（例如法向比力/载荷限制）；
5. 在 B33 解析基线上做多训练种子 PPO；
6. 实机/半实物云台参数标定。
