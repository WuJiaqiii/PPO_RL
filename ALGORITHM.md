# 当前算法结构与实现说明

主线：**B43 head-on + B44 主动重捕获**，基础控制器为 B37-B。

## 1. 任务定义

- 目标：25 cm 球几何首次进入（`capture.require_visible=false`），不是“可见进入”；
- 目标：10 km 级空域内 100 m/s 固定翼目标，追踪机速度上限 125 m/s；
- 物理：AirLib 6DOF 固定翼，1000 Hz 物理，50 Hz 控制；
- 相机：几何投影/伺服云台模型；
- B43：目标方向 −X、追踪机 +X；使用 2 m 目标视在尺寸保证 0.5–1.5 km 可见，捕获球仍 0.25 m；
- B44：在 B37-B/B43 基础上增加目标状态外推、预测式搜索、确认帧与终端保护。

## 2. 数据流

```text
目标运动 → 合成相机/云台投影 → 观测图像量测
                ↓
        目标状态估计（位置/速度/加速度）
                ↓
          LOS、PN/APN、速度规划
                ↓
      bank/pitch/throttle/yaw-rate 控制
                ↓
           AirLib 6DOF 固定翼
```

B44 的目标丢失分支在状态估计与控制之间插入 LOST/SEARCH 状态机。

## 3. 目标状态估计

观测到目标时，由当前视线（raw）更新目标世界位置与速度；B44 开启 `coast_target` 后：

```text
p_target = p_own - raw
v_target = filtered vehicle velocity - d(raw)/dt
p_target_pred = p_target + v_target * Δt
```

丢失期间目标世界位置按最后速度外推，避免观测向量直接归零。速度与加速度估计均有低通/限幅。

## 4. 制导

- B37-B 使用 augmented PN：位置/速度/加速度 LOS 项组合为期望加速度；
- 期望加速度投影到机体系，得到滚转需求；body-frame bank 与 `bank_gain=1.8` 用于补偿横侧通道；
- 通过接近段速度规划降低闭合速度，增加终端修正时间；
- 垂直通道用垂直 PN 与俯仰配平；
- 执行器延迟补偿使用预测指令状态。

## 5. B44 主动重捕获

### 状态机

```text
0 TRACK    目标可见，正常制导
1 COAST    丢失 < grace，目标状态外推
2 SEARCH   丢失 ≥ grace，朝预测目标位置转向搜索
3 CONFIRM  重新可见，连续确认后回 TRACK
```

### 搜索控制

SEARCH 中：

```text
p_pred = p_target + v_target * lead_s
los_pred = p_pred - p_own
psi_des = atan2(los_pred_y, los_pred_x)
search_bank = clamp(k_hdg * wrap(psi_des - psi), ±reacquire_bank)
speed_des = |v_target|
```

- 近距 `R < terminal_lost_guard_m` 时，coast 时间延长到 `terminal_lost_hold_s`；
- `reacquire_confirm_frames` 连续可见帧满足后才回 TRACK，避免边缘噪声抖动；
- 丢失/重捕获事件写入 validation row 与 validation.json 聚合结果。

### 主要参数

```yaml
capture:
  coast_target: true
  reacquire: true
  reacquire_grace_s: 0.3
  reacquire_bank_deg: 55.0
  reacquire_heading_gain: 1.2
  reacquire_confirm_frames: 3
  reacquire_lead_s: 0.2
  terminal_lost_guard_m: 50.0
  terminal_lost_hold_s: 0.5
```

## 6. 固定翼控制器

- 滚转：由横向加速度需求映射为 bank angle；机体系滚转与 heading/bearing 小项共同生成；
- 俯仰：PN 垂直项 + 配平迎角 + 俯仰角误差；
- 油门：速度误差反馈，限幅到允许范围；
- 偏航率：协调转弯 `g*tan(phi)/V`；
- 姿态限幅：`max_bank_deg`、`max_rate`、倾角/速度/边界约束。

## 7. 相机与场景

- 相机模式：`world`、`body`、`gimbal`、`gimbal_servo`；
- 云台：pan/tilt 限幅、速率/加速度限制、PD + 前馈；
- 目标可见性由投影尺寸、FOV margin、最小像素等几何条件决定；
- B43 的 head-on 目标尺寸为 2 m；B44 保持同样任务口径。

## 8. 配置

```text
configs/capture_fixedwing_b37_delay.yaml              B37-B 同向基线
configs/capture_fixedwing_b37_headon.yaml             B43 head-on 基线
configs/capture_fixedwing_b37_reacquire.yaml          B44 同向
configs/capture_fixedwing_b37_headon_reacquire.yaml   B44 head-on
```

## 9. 验证

```bash
# B43
python validate.py --config configs/capture_fixedwing_b37_headon.yaml \
  --suite headon --seeds 429101 429102 429103 429104 429105

# B44 head-on
python validate.py --config configs/capture_fixedwing_b37_headon_reacquire.yaml \
  --suite b44_headon --seeds 429101 429102 429103 429104 429105
```

验证输出：`validation.json`、`validation_rows.csv`、`validation.md`；`scenario_report.py` 生成图表。

## 10. 当前限制

- 目标轨迹为开环预生成，不是在线反应式对手；
- B44 没有独立云台搜索模式；相机仍按目标几何/指向模型给出；
- 高速目标穿过后，固定翼大转弯半径会限制重捕获；
- 合成相机不是视觉检测模型；没有真实图像延迟/遮挡链路；
- B44 正式 20 种子结果待运行。
