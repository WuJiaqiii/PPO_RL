# Batch31：3D APN、真实云台与终端消融

版本：31.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（按要求不新建分支，继续使用统一实验分支）

## 1. 本版修改

### 1.1 Batch30 结果暴露的两个问题

1. **PN/APN 只用了侧向分量**，垂直通道仍沿用 PD 的 `gamma_des`；Batch30 的结论不能代表完整 3D 制导。
2. **shadow 在 world/body 模式下没有真正使用真值目标**：原实现只在 gimbal 和 shadow 条件中返回 `raw_true`，world/body 仍用图像误差。Batch31 已统一为 shadow 使用真值目标状态，并修正 `failures()` 的诊断标签。

### 1.2 新增三维 PN/APN

- `capture.pn_vertical_gain` 默认 **0.5**；
- PN/APN 的垂直分量通过 `gamma_des + gain * atan2(-a_normal_z, g)` 加入俯仰/航迹角；
- 2D 对照：`pn_vertical_gain: 0.0`；
- 终端 `apn_terminal` 的垂直通道使用 APN，不使用不稳定的终端相对速度垂直项。

结果：world 下 2D APN 17/75，3D APN **45/75**；配对 **+32 / -4** 回合。垂直 PN 是 Batch30 后最重要的制导修复。

### 1.3 真实两轴云台（gimbal_servo）

保留原 `gimbal` 理想模型，新增 `gimbal_servo`：

- pan/tilt 角度、角速度、角加速度状态；
- 目标方位/俯仰误差 → 角速率指令；
- 角速率限制和角加速度限制；
- pan/tilt 机械限位（默认 ±75°/±55°）；
- 相机实际投影，不再假设目标始终居中；
- 相机坐标到世界坐标的观测转换；
- 训练 reset 时清零云台状态。

当前仍是“真值目标驱动伺服”的模型：没有目标检测丢失、图像延迟、遮挡和云台控制器跟踪延迟，下一版才能称为完整视觉云台。

新增参数：

```yaml
world:
  camera:
    mode: world            # world | body | gimbal | gimbal_servo
    gimbal_servo_rate_deg_s: 120
    gimbal_servo_accel_deg_s2: 600
    gimbal_servo_gain: 8.0
```

### 1.4 终端速度与切换

- 新增 `capture.terminal_speed_control`；
- 终端按 `target_speed + closing_des` 重新规划速度指令；
- 保留原 `apn_terminal` 作为终端 LOS/相对速度对齐模式。

实测：`terminal_speed_control` 在当前终端切换与 1 m 条件下没有带来收益；终端切换本身在 `gimbal` 下从 APN 的 69/75 降到 61/75。下一版应先修终端切换，而不是继续加终端规则。

### 1.5 新增变体

- `e1_apn_2d`、`e1_apn`（3D）
- `e1_pn_2d`
- `e1_terminal_2d`、`e1_terminal_speed`
- `e2_gimbal_pp`
- `e2_gimbal_terminal_speed`
- `e2_servo_pd / pp / pn / apn / terminal / terminal_speed`
- `e3_ppo_apn`、`e3_ppo_servo_apn`

## 2. 第一轮正式结果

5 个测试种子（429101–429105），每个 variant 75 回合；固定控制器；0.25 px 抖动；100 m/s 目标；125 m/s cap。

| Variant | 相机 | 制导 | 捕获 | 捕获率 | 中位时间 | 均值最小距离 | 失败 |
|---|---|---|---:|---:|---:|---:|---|
| e1_apn_2d | world | APN 2D | 17/75 | 22.7% | 10.72 s | 4.63 m | visibility 58 |
| e1_apn | world | APN 3D | 45/75 | 60.0% | 7.28 s | 1.08 m | visibility 30 |
| e2_gimbal | gimbal | terminal + 3D | 61/75 | 81.3% | 7.28 s | 0.97 m | visibility 14 |
| e2_gimbal_apn | gimbal | APN 3D | **69/75** | **92.0%** | 7.32 s | 0.87 m | visibility 6 |
| e2_gimbal_pp | gimbal | PP | 25/75 | 33.3% | 13.64 s | 8.81 m | visibility 50 |
| e2_servo_apn | gimbal_servo | APN 3D | **59/75** | **78.7%** | 7.28 s | 0.93 m | visibility 16 |
| e2_servo_terminal | gimbal_servo | terminal + 3D | 52/75 | 69.3% | 7.15 s | 1.05 m | visibility 23 |

95% Wilson 区间：

- e1_apn_2d：22.7%（14.7–33.3%）
- e1_apn：60.0%（48.7–70.3%）
- e2_gimbal：81.3%（71.1–88.5%）
- e2_gimbal_apn：**92.0%（83.6–96.3%）**
- e2_servo_apn：**78.7%（68.1–86.4%）**
- e2_servo_terminal：69.3%（58.2–78.6%）
- e2_gimbal_pp：33.3%（23.7–44.6%）

### 分目标族

| Variant | retain | surge | turns | climb | mixed |
|---|---:|---:|---:|---:|---:|
| e1_apn_2d | 6/15 | 4/15 | 2/15 | 5/15 | 0/15 |
| e1_apn | 15/15 | 11/15 | 3/15 | 11/15 | 5/15 |
| e2_gimbal | 15/15 | 15/15 | 8/15 | 15/15 | 8/15 |
| e2_gimbal_apn | 15/15 | 15/15 | 11/15 | 15/15 | 13/15 |
| e2_gimbal_pp | 5/15 | 6/15 | 4/15 | 6/15 | 4/15 |
| e2_servo_apn | 15/15 | 12/15 | 7/15 | 14/15 | 11/15 |
| e2_servo_terminal | 14/15 | 12/15 | 7/15 | 14/15 | 5/15 |

关键：

- **3D 垂直 PN/APN 是这一轮的最大改进**：world 60.0%，且 `retain` 从 6/15 到 15/15，`mixed` 从 0/15 到 5/15。
- **理想 gimbal + 3D APN 达到 92.0%**；`turns` 11/15、`mixed` 13/15，剩余失败 6 回合。
- **真实伺服云台 + 3D APN 为 78.7%**：相比理想云台损失 10 个回合（配对：理想比伺服多赢 11、少输 1），这是角速率/角加速度/视场限制的真实代价。
- **`apn_terminal` 目前比纯 APN 差**：理想云台 61 vs 69，伺服云台 52 vs 59；当前终端切换应视为待修而不是最终方案。
- **PP 在 gimbal 下仍然差**：25/75，`mixed` 4/15；纯追踪不是 gimbal 下的主方案。
- 当前所有非 shadow 失败仍为 `visibility`；0 次超速/倾角越界；峰值倾角约 58.6–59.2°，峰值速度 124.6–125 m/s。

### 配对

| 对比 | 新模型赢 | 新模型输 | 共同捕获 | 配对时间中位数 |
|---|---:|---:|---:|---:|
| e1_apn_2d → e1_apn | +32 | -4 | 13 | 0.0 s |
| e2_gimbal → e2_gimbal_apn | +8 | -0 | 61 | 0.0 s |
| e2_gimbal_apn → e2_servo_apn | +1 | -11 | 58 | 0.0 s |
| e2_gimbal_apn → e2_gimbal_pp | +1 | -45 | 24 | +2.18 s |

## 3. 结论

1. **Batch30 的“PN/APN 无效”是 2D 实现的结论，不是 3D 结论。** 加入垂直 PN 后，APN 从 17/75 提升到 45/75；这是本轮最重要的修复。
2. **当前最佳组合是 gimbal + 3D APN**：69/75（92%），剩余失败 6 回合，集中在 `turns`/`mixed`。
3. **真实伺服云台是可用的**：59/75（78.7%），没有出现灾难性下降；但角速率/角加速度限制造成约 10 个回合损失，仍需真实检测延迟和遮挡。
4. **终端切换和 terminal speed control 目前没有收益**：应先修终端切换/捕获角/速度调度，不要把它作为主方案。
5. **PP 不适合作为全局制导**；尽管之前 2D 情况下 mixed 4/15，但整体捕获率、时间和最小距离都明显更差。
6. **PPO 仍未在这一版重跑**；当前最佳解析基线已到 92%，下一步的 RL 必须在 gimbal + APN 强基线上做残差，而不是先用 PPO 解决问题。

## 4. 建议的下一轮实验

优先级：

1. **修终端切换**：
   - 比较 APN 直接跑到捕获、APN 在 10/15/20 m 切换、不同 terminal_gain/closing；
   - 终端切换目前降低 8/75，先定位是触发距离、垂直速度、捕获角还是速度调度。
2. **改进 turns/mixed**：
   - 3D APN 的 gain、目标加速度估计延迟、捕获角；
   - 目标转弯率自适应或轻量 NMPC；
   - 当前剩余 6 个失败在 turns 4、mixed 2；这是下一阶段重点。
3. **真实 gimbal/感知**：
   - 在 `gimbal_servo` 上加检测延迟、丢帧、遮挡、检测误差；
   - 云台控制器帧率/速率与机体控制频率；
   - 目标状态 EKF/UKF，目标加速度估计；
   - 目前 gimbal_servo 仍是真值目标驱动，不能当作实机。
4. **PPO**：
   - 使用 `e3_ppo_apn` 或 `e3_ppo_servo_apn`，不要用 terminal 版本；
   - 多训练种子、5–10 测试种子、多验证点；
   - 只在强基线上做残差/门控，奖励加入 FOV/可见性和 3D 终端。
5. **高保真模型**：
   - 当前峰值倾角 58.6–59.2°、速度 125 m/s，包线接近上限；下一步再检查真实控制面/失速/推进。

## 5. 运行指令

与 Batch30 相同，继续使用统一分支和 `batch30.py`：

```bash
cd /media/kaneki/5490675f-8f6a-4932-bae3-f457edde3ca0/wujiaqi/UAV_RF/code-dsh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate airsim
git pull --ff-only

SEEDS="429101 429102 429103 429104 429105"
OUT="runs/b31_ablation"
```

关键消融：

```bash
for v in e1_apn_2d e1_apn; do
  python -u batch30.py full --variant "$v" --out "$OUT" --seeds $SEEDS
done

for v in e2_gimbal e2_gimbal_apn e2_gimbal_pp; do
  python -u batch30.py full --variant "$v" --out "$OUT" --seeds $SEEDS
done

for v in e2_servo_pd e2_servo_pp e2_servo_pn e2_servo_apn e2_servo_terminal; do
  python -u batch30.py full --variant "$v" --out "$OUT" --seeds $SEEDS
done
```

E3：

```bash
for seed in 3001 3002 3003; do
  python -u batch30.py all \
    --variant e3_ppo_apn \
    --train-seed "$seed" \
    --out "runs/b31_e3_s${seed}" \
    --seeds $SEEDS
done
```

当前运行结果目录：`runs/b31_ablation/<variant>/full/`。
