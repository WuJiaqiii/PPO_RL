# 高速固定翼 25 cm 首次进入：Head-on 与主动重捕获

本仓库是固定翼高速目标跟踪的 **B43/B44 主线**：

- **B43**：目标反向飞行的 head-on 场景验证；
- **B44**：目标丢失后的预测式主动重捕获；
- 基础制导控制器：**B37-B**（augmented PN + body-frame bank + delay compensation），25 cm 几何首次进入。

任务中目标速度 100 m/s、追踪机速度上限 125 m/s；物理步长 1000 Hz，控制 50 Hz；AirLib 6DOF 固定翼；相机为几何投影模型。

## 当前状态

| 模块 | 状态 |
|---|---|
| B37-B 25 cm 基线 | 保留；作为 B43/B44 的公共基线 |
| B43 head-on | 已补全：支持目标方向 −X、head-on 配置、head-on suite |
| B44 预测式重捕获 | 已实现；正式 20 种子结果待运行 |
| 历史 PPO/PPN 与 B36 支持 | 已从主线清理 |

## B43 已验证结果

- 配置：B37-B；目标沿 −X；相对速度最大约 225 m/s；25 cm 几何捕获；目标视在尺寸 2 m；初始偏差/姿态随机为零；
- 范围：15 条件 × 20 种子 = 300 episodes；
- 结果：**108/300（36.0%）**，95% Wilson CI 30.8–41.6%；中位捕获时间 4.70 s；
- 初始距离 500/750/1000/1250/1500 m：**15/20/65/45/60%**；
- 失败几乎全部为 `position`：高速穿越后目标丢失，当前基线没有有效重建目标几何；
- 详细任务定义和结果见 [BATCH43.md](BATCH43.md)。

注意：B43 使用 2 m 目标视在尺寸以保证 0.5–1.5 km 可见性；**捕获球仍为 0.25 m**。同时它使用精确 head-on 初态，不能直接与此前同向结果作单因素方向对照。

## B44 主动重捕获

B44 在目标丢失后进入四态状态机：

```text
0 TRACK    目标可见，正常制导
1 COAST    丢失 < 0.3 s，目标状态外推
2 SEARCH   丢失 ≥ 0.3 s，朝预测目标位置转向搜索
3 CONFIRM  连续可见帧确认后回到 TRACK
```

新增配置：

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

实现的细节：

- 使用 `target_world + target_velocity` 的外推目标计算预测 LOS；
- 用预测 LOS 的航向误差产生搜索滚转，而不是仅按最后一次横向符号掉头；
- 近距终端丢失时延长 coast 时间，不立即做大滚转搜索；
- validation row 中增加 `reacquire_loss_events`、`reacquire_reacq_events`；
- `validation.json` 记录上述事件的均值；
- 只保留预测式重捕获。

详细说明见 [BATCH44.md](BATCH44.md)。

## 安装与构建

依赖：

```bash
python -m pip install "PyYAML>=6" "torch>=2.1" "numpy>=1.23" "matplotlib>=3.7" "Pillow>=9.5"
```

AirLib 固定翼二进制：

```bash
# 默认读取 ../AirSim/AirLib；也可设置 AIRSIM_ROOT
export AIRSIM_ROOT=/path/to/AirSim
bash build_airlib.sh
```

运行时会加载 `build/airlib.so`。

## 运行

### B43：head-on 验证

```bash
python validate.py \
  --config configs/capture_fixedwing_b37_headon.yaml \
  --suite headon \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b43_headon_20
```

### B44：同向主动重捕获

```bash
# 基线：B37-B，无主动重捕获
python validate.py \
  --config configs/capture_fixedwing_b37_delay.yaml \
  --suite b44_reacquire \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b44_baseline_same

# B44：预测式主动重捕获
python validate.py \
  --config configs/capture_fixedwing_b37_reacquire.yaml \
  --suite b44_reacquire \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b44_same
```

### B44：head-on 主动重捕获

```bash
# 基线：B43，无主动重捕获
python validate.py \
  --config configs/capture_fixedwing_b37_headon.yaml \
  --suite b44_headon \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b44_baseline_headon

# B44：预测式主动重捕获
python validate.py \
  --config configs/capture_fixedwing_b37_headon_reacquire.yaml \
  --suite b44_headon \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b44_headon
```

### 单回合视频

```bash
python visualize.py \
  --config configs/capture_fixedwing_b37_headon_reacquire.yaml \
  --condition headon_r1000 --seed 429101 \
  --out runs/b44_visual/headon_r1000
```

输出包括 `camera.mp4`、`trajectory3d.mp4`、速度/过载曲线、dashboard 和 telemetry。

### 报告与测试

```bash
python scenario_report.py --json runs/b44_headon/validation.json --out runs/b44_headon/report
python -m unittest -v tests/test_capture.py
```

## 目录

```text
configs/
  capture_fixedwing_b37_delay.yaml              B37-B 同向基线
  capture_fixedwing_b37_headon.yaml             B43 head-on 基线
  capture_fixedwing_b37_reacquire.yaml          B44 同向
  capture_fixedwing_b37_headon_reacquire.yaml   B44 head-on
follow/
  capture.py        捕获判定、目标状态估计、B44 重捕获状态机
  guidance.py       LOS/PN/APN 与速度规划
  scene.py          合成相机/云台/AirLib 场景
  fixedwing_motion.py  目标轨迹生成
  gimbal.py         伺服云台
  airlib.py         AirLib 批量桥接
  config.py         配置校验
  schedule.py       课程/验证种子日程（配置校验使用）
  visualize.py      录制与绘图
  plant.py          基础状态与积分
validate.py         B43/B44 批量验证
visualize.py        单回合录制 CLI
scenario_report.py  验证结果绘图
headon_report.py    B43 head-on 图表
tests/test_capture.py
native/airlib.cpp
build_airlib.sh
runs/b43_headon_20/        B43 正式验证
runs/b43_headon_20/report/ B43 图表
runs/b43_headon_visual/    B43 代表视频
```

## 当前限制

- 目标仍是开环预生成轨迹，不是反应式对手；
- B44 搜索是飞机转向 + 预测 LOS，没有独立云台扫描模式；
- 固定翼 100 m/s、55° bank 转向半径约 700 m；高速目标穿过后重新捕获仍受物理限制；
- AirLib 相机是合成投影，不是实拍或 Unreal/TurboPixel 渲染；
- B44 目前只有代码和 smoke 验证，正式 20 种子结果尚未生成；
- 25 cm 捕获仍受终端丢失、执行器延迟与观测噪声限制。
