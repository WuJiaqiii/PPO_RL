# B44：目标丢失后的预测式主动重捕获

## 1. 背景

B37-B 默认：

```yaml
coast_target: false
# 未启用 reacquire
```

目标不可见后与目标相关的观测向量归零，没有预测目标状态，也没有搜索/转向指令。B43 head-on 的失败几乎全部为 `position`；目标在高速对向接近时穿过相机视场后，控制器没有主动重建目标几何。

## 2. B44 新增功能

配置开关：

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

状态机：

```text
0 TRACK     目标可见，正常 PN/body-bank 制导
1 COAST     丢失后 < grace，保持目标状态外推
2 SEARCH    丢失后 > grace，朝预测目标位置转向搜索
3 CONFIRM   重新进入视场，连续确认若干帧
```

实现要点：

- 使用 `target_world` + `target_velocity` 的外推目标，计算预测 LOS，以 heading error 产生搜索滚转；
- `reacquire_confirm_frames` 要求连续可见后再回 TRACK，避免边缘噪声造成模式抖动；
- `terminal_lost_guard_m` 在近距终端丢失时延长 coasting 保持时间，不立即做大滚转搜索；
- SEARCH 中保持目标速度巡航并限制滚转/俯仰；目标预测无效时回退到最后横向符号；
- 每次丢失/重捕获事件计数写入 validation row：`reacquire_loss_events`、`reacquire_reacq_events`。

主要代码：

- `follow/capture.py`：`_update_reacquire`、`command`、`FixedWingCaptureFlight` 初始化；
- `validate.py`：`b44_reacquire`、`b44_headon` 两个 suite；
- `configs/capture_fixedwing_b37_reacquire.yaml`：同向 B37-B 的 B44 变体；
- `configs/capture_fixedwing_b37_headon_reacquire.yaml`：B43 head-on 的 B44 变体。

## 3. 验证设计

建议两组对照，每组 20 个种子：

| 组别 | 目的 | 配置 |
|---|---|---|
| 基线 | B37-B / B43 不加主动重捕获 | `capture_fixedwing_b37_delay.yaml` 或 `capture_fixedwing_b37_headon.yaml` |
| B44 | 预测式搜索 + 确认 + 终端保护 | `capture_fixedwing_b37_reacquire.yaml` 或 `capture_fixedwing_b37_headon_reacquire.yaml` |

指标：

- 捕获率 / 95% Wilson CI；
- `reacquire_loss_events`：丢失事件次数；
- `reacquire_reacq_events`：重捕获事件次数；
- 最终捕获与否；
- 失败类型（position / bounds / speed / timeout）；
- 捕获时间；
- 视频中 mode 切换和目标重新进入视场。

## 4. 运行指令

### 4.1 同向 B37-B 场景

```bash
# 基线（B37-B 无主动重捕获）
python validate.py --config configs/capture_fixedwing_b37_delay.yaml \
  --suite b44_reacquire \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b44_baseline_same

# B44 同向
python validate.py --config configs/capture_fixedwing_b37_reacquire.yaml \
  --suite b44_reacquire \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b44_same
```

### 4.2 Head-on 场景

```bash
# 基线（B43 head-on，无主动重捕获）
python validate.py --config configs/capture_fixedwing_b37_headon.yaml \
  --suite b44_headon \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b44_baseline_headon

# B44 head-on
python validate.py --config configs/capture_fixedwing_b37_headon_reacquire.yaml \
  --suite b44_headon \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b44_headon
```

## 5. 结果查看

```bash
# 条件汇总
cat runs/b44_headon/validation.md

# 逐 episode 的丢失/重捕获事件
python - <<'PY'
import csv, collections
rows = list(csv.DictReader(open('runs/b44_headon/validation_rows.csv')))
for cond in sorted({r['condition'] for r in rows}):
    rs = [r for r in rows if r['condition'] == cond]
    print(cond,
          'capture', sum(r['captured'] == 'True' for r in rs), '/', len(rs),
          'loss_events', sum(int(r['reacquire_loss_events']) for r in rs),
          'reacq_events', sum(int(r['reacquire_reacq_events']) for r in rs))
PY
```

## 6. 实现限制

- 本版搜索是**飞机转向 + 预测 LOS**，没有新增独立云台扫描模式；模拟相机会持续按目标几何指向。
- 目标仍为开环预生成轨迹；B44 的目标预测仍是当前 target state，不是学习式对抗。
- 固定翼 100 m/s、55° bank 的转弯半径约 700 m；高速目标从正前方穿过后，主动重捕获即使触发，也可能来不及形成 25 cm 首次进入。
- 本版只保留预测式重捕获；正式结果以 20 种子 validation 为准。
