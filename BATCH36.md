# Batch36：目标丢失后主动重捕获与执行器延迟补偿

版本：36.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（统一分支，未新建）

## 1. 背景

B35 的 25 cm 几何捕获：

- 名义 20 种子：240/300（80.0%）；
- 5 种子失败分析：9 次失败全部是 `bounds`/`position`，不是目标可见性；
- 失败发生在 20–45 s，目标可见比例降至 0.27–0.42；
- 执行器延迟 20/40 ms 时，B35 只有 61.3%/29.7%。

两条候选优化：

- **B36-A**：目标丢失后主动 turn-back / reacquire；
- **B36-B**：控制指令延迟补偿（预测指令生效时的自身姿态与目标几何）。

本轮按 25 cm **几何进入**评估，`capture.require_visible=false`。25 cm 可见进入仍不是本次目标。

## 2. B36-A：目标丢失后主动重捕获

### 2.1 代码修改

`follow/capture.py` 增加 TRACK → LOST/COAST → SEARCH 状态机：

- 可见时：TRACK；
- 连续丢失超过 `reacquire_grace_s`：进入 SEARCH；
- SEARCH：按最后观测到的目标横向方向给出 ±`reacquire_bank_deg` 滚转，保持目标速度巡航并等待目标重新进入 FOV；
- 重新看见：立刻回到 TRACK；
- 丢失期间使用最后可见目标世界位置 + 目标速度外推；
- 新增配置见 `configs/capture_fixedwing_b36_reacquire.yaml`。

关键参数：

```yaml
capture:
  reacquire: true
  coast_target: true
  reacquire_grace_s: 0.4
  reacquire_bank_deg: 55.0
```

### 2.2 实验设计

- 任务：25 cm 几何进入；
- 条件：nominal；
- 种子：20 个（429101–429120）；
- 基线：B35（240/300）；
- 处理：B36-A；
- 指标：捕获率、失败原因、捕获时间、目标丢失/重捕获行为；
- 命令：

```bash
python validate.py --config configs/capture_fixedwing_b36_reacquire.yaml \
  --variant b33_best --suite reacquire \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b36_reacquire
```

### 2.3 结果

| 配置 | 20 种子捕获 | 5 种子筛选 |
|---|---:|---:|
| B35 | 240/300（80.0%） | 66/75 |
| B36-A | **240/300（80.0%）** | 66/75 |

**B36-A 没有带来成功率增益。**

5 种子失败结构从 B35 的 `bounds:5, position:4` 变为 B36-A 的 `position:9`：turn-back 防止了飞出边界，但没有成功完成第二次捕获。原因：

- 目标已越过后，固定翼转向 55° bank 需要较长时间；
- 目标继续 100 m/s 前进，重新进入 FOV 后往往已超出剩余捕获窗口；
- 当前搜索只是单一方向持续滚转，没有搜索扇区、时间约束或第二次拦截几何；
- 单纯“有目标状态外推”不能替代**重新捕获 + 第二次拦截**的完整策略。

结论：**B36-A 保留为可选实验模块，不推荐作为主算法；需要更完整的多圈/扇区搜索或 360°/后向传感器才可能有效。**

## 3. B36-B：执行器延迟补偿

### 3.1 代码修改

`FixedWingCaptureFlight.command()` 在 `delay_compensate=true` 时读取：

```yaml
disturbance:
  actuator_delay_steps: N
```

并预测命令真正到达执行器时的：

```text
phi_ctrl   = phi   + p * N * dt
theta_ctrl = theta + q * N * dt
psi_ctrl   = psi   + r * N * dt
raw_ctrl   = raw   + (v_own - v_target) * N * dt
```

- 使用预测姿态计算 `p_des/q_des`；
- 使用预测目标相对几何计算期望速度、LOS/PN 项和机体系目标方位；
- 不改变目标状态估计和延迟仿真本身；
- 新增配置 `configs/capture_fixedwing_b36_delay.yaml`。

### 3.2 实验设计

- 任务：25 cm 几何进入；
- 条件：actuator delay 1 步（20 ms）/ 2 步（40 ms）；
- 种子：20 个；
- 基线：B35（delay1 184/300，delay2 89/300）；
- 处理：B36-B；
- 指标：捕获率、捕获时间；
- 命令：

```bash
python validate.py --config configs/capture_fixedwing_b36_delay.yaml \
  --variant b33_best --suite delay \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b36_delay
```

### 3.3 结果

5 种子筛选：

| 条件 | B35 | B36-B |
|---|---:|---:|
| delay 1 步（20 ms） | 46/75 | **54/75** |
| delay 2 步（40 ms） | 23/75 | **27/75** |

20 种子：

| 条件 | B35 | B36-B | 增量 |
|---|---:|---:|---:|
| delay 1 步（20 ms） | 184/300（61.3%） | **191/300（63.7%）** | +7/300 |
| delay 2 步（40 ms） | 89/300（29.7%） | **97/300（32.3%）** | +8/300 |
| 合计 | 273/600（45.5%） | **288/600（48.0%）** | +15/600 |

**B36-B 在 20 种子大样本上有一致但有限的增益，尤其 5 种子筛选下 +8/+4；40 ms 延迟仍只有 32.3%，说明当前只补偿了“目标/姿态预测”，尚未补偿内环速率指令延迟本身。**

### 3.4 为什么只有限

当前 B36-B 做的是：

- 目标相对几何、姿态的前瞻预测；
- 但 C++ AirLib 的角速率内环仍接收延迟后的指令；
- 控制指令本身的相位滞后、rate loop 的延迟仍未补偿；
- 20/40 ms 下，内环 phase margin 仍是主要瓶颈。

进一步需要：

- Smith predictor / 状态空间延迟观测器，显式估计延迟后的自身速率；
- 速率指令 lead 或 LQR 延迟补偿；
- 降低内环增益/增加相位裕度；
- 将 `applied` 缓冲和真实延迟反馈到控制器。

## 4. 两个实验批次总结

| 批次 | 代码改动 | 实验 | 结果 |
|---|---|---|---:|
| A | 丢失后 turn-back/SEARCH/REACQUIRE | 25 cm nominal，20 种子 | 240/300 → 240/300，无增益 |
| B | 目标/姿态延迟预测 | 25 cm delay1/delay2，20 种子 | 273/600 → 288/600，+15/600 |

当前建议：

1. **B36-B 延迟补偿可保留**，但需继续做内环延迟补偿；
2. **B36-A 不推荐作为主算法**，turn-back 没有完成第二次捕获；需要更完整的搜索/拦截或 360° 传感器；
3. 25 cm 名义 80% 的主要失败仍是“第一次交会错过后的复捕能力”和“第一交会精度”；
4. 下一轮优先：内环延迟预测/补偿、目标状态滤波、第二次拦截几何，而不是继续调 PN gain。

## 5. 配置与运行

```bash
# B36-A
python validate.py --config configs/capture_fixedwing_b36_reacquire.yaml \
  --variant b33_best --suite reacquire --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b36_reacquire

# B36-B
python validate.py --config configs/capture_fixedwing_b36_delay.yaml \
  --variant b33_best --suite delay --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b36_delay
```

本轮结果目录：

```text
runs/b36_reacquire/
runs/b36_delay/
```
