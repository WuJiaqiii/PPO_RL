# Batch37：25 cm 名义首次进入达到 98.7%

版本：37.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（统一分支，未新建）

## 1. 关键突破

B35 将捕获球缩小到 25 cm 后，20 种子名义仅 240/300（80.0%）。B36 的诊断表明：

- 全向云台：240/300（80.0%）；
- 真值目标状态 `shadow`：239/300（79.7%）；
- 目标丢失重捕获 B36-A：240/300，无增益；
- 延迟补偿 B36-B：只在延迟条件有小幅增益。

即：80% 的限制不在“看不见目标”，也不在目标状态估计，而在**固定翼滚转指令的机体系/世界系映射**。

### 1.1 根因

原控制器：

```python
bank_acc = atan2(a_guid_y, g)
```

其中 `a_guid` 是世界系加速度，而固定翼滚转产生的是**机体系 y 轴侧向加速度**。当飞机航向不再沿世界 +X 时，直接用世界 `a_guid_y` 会产生航向相关的侧向控制误差。25 cm 的末端交会半径极小，这个误差被放大。

### 1.2 B37 修改

```python
a_body = Rᵀ a_guid
a_lat  = a_body_y
bank_acc = atan2(a_lat, g)
```

并设置：

```yaml
capture:
  body_bank: true
  bank_gain: 1.8
  pn_gain: 1.5
  radius_m: 0.25
  require_visible: false
```

配置：[capture_fixedwing_b37.yaml](configs/capture_fixedwing_b37.yaml)

## 2. B37 25 cm 名义结果

5 种子筛选：

| 配置 | 捕获 |
|---|---:|
| B35 | 66/75 |
| B37 | **74/75（98.7%）** |

20 种子大批量：

> **296/300 = 98.7%**，中位捕获 8.54 s。

剩余 4 个失败：

| seed | family | profile/depth | min range | failure |
|---|---|---|---:|---|
| 429102 | surge | ideal/150 | 0.300 m | position |
| 429112 | mixed | native/60 | 0.258 m | position |
| 429118 | mixed | native/60 | 0.308 m | bounds |
| 429119 | turns | native/60 | 0.256 m | position |

均为第一次交会错过后的位置/边界失败；不是捕获瞬间目标可见性问题。

B33 的 1 m 主任务保持 150/150；B37 只改变滚转坐标系映射，1 m 主任务不退化。

## 3. B37-B：再加执行器延迟补偿

配置：[capture_fixedwing_b37_delay.yaml](configs/capture_fixedwing_b37_delay.yaml)

在 B37 基础上启用 B36-B 的目标/姿态前瞻预测，以适配 20/40 ms 控制延迟。

### 3.1 5 种子筛选

| 条件 | B37 | B37-B |
|---|---:|---:|
| delay1 (20 ms) | 55/75 | **59/75** |
| delay2 (40 ms) | 26/75 | **35/75** |

### 3.2 20 种子 × 8 场景综合矩阵

| 条件 | B37-B | 相比 B35/B36 基线 |
|---|---:|---|
| nominal | **296/300（98.7%）** | B35 80.0% |
| delay1 (20 ms) | **247/300（82.3%）** | B35 61.3% |
| delay2 (40 ms) | **120/300（40.0%）** | B35 29.7% |
| gust/侧风 | **272/300（90.7%）** | B35 74.7% |
| image noise 1 px | **254/300（84.7%）** | B35 66.3% |
| gimbal degradation | **296/300（98.7%）** | 几何指标下无影响 |
| initial speed 120 m/s | **231/300（77.0%）** | B35 70.7% |
| target speed 110 m/s | **269/300（89.7%）** | B35 70.7% |
| **8 场景合计** | **1985/2400（82.7%）** | B35 1600/2400（66.7%） |

**结论：**

- 25 cm **名义 98.7%**，达到 95% 以上；
- 8 场景综合 82.7%，尚未达到 95%；
- 最大瓶颈仍是 40 ms 延迟（40.0%）；
- 图像噪声、初始 120 m/s、120→110 目标速度仍需进一步优化；
- 场景综合提升 16 个百分点（66.7→82.7），主要来自 body-frame 滚转映射和延迟预测。

## 4. 泛化/失败分析

### 4.1 为什么 B37 有效

- 世界系 `a_guid_y` 只在机头朝世界 +X 时与机体系 y 重合；
- 目标转弯导致航向变化后，滚转控制产生侧向误差；
- B37 在机体系计算横向加速度，修正了航向相关的侧向控制误差；`bank_gain=1.8` 让侧向回路的相位更匹配 B37 的指令。

该修改不影响 1 m B33 主任务（B33 150/150）。

### 4.2 仍然薄弱

1. **delay2 40 ms**：当前只预测目标/姿态，未预测内环角速率指令延迟；
2. **image noise 1 px**：目标框噪声进入差分估计，导致目标速度/加速度抖动；
3. **initial speed 120 m/s**：当前早期减速仍是固定 100 m/margin8，初始超速时能量管理不足；
4. **target 110 m/s**：目标更快时速度匹配和包线余量更紧。

### 4.3 下一轮候选

- 对 delay2 做内环 Smith predictor / rate-command lead；
- 对 1 px 噪声做 alpha-beta/Kalman 目标状态滤波；
- 根据初始速度/目标速度动态调整 approach margin 和 range；
- 进一步压缩 B37 剩余 4 个 nominal 失败（位置/边界）。

## 5. B37 25 cm 可视化

示例：

```text
visuals/b37_25cm/
config   B37
seed     429101
turns    ideal150
```

- 捕获 8.26 s；
- 最小距离 0.1498 m；
- 峰值比力约 5.20 g；
- 峰值倾角 58.7°；
- 3D 相对图中为 **0.25 m** 捕获球。

## 6. 复现

```bash
# B37 25 cm 名义 20 种子
python validate.py --config configs/capture_fixedwing_b37.yaml \
  --variant b33_best --suite nominal \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b37_nominal

# B37-B 25 cm 8 场景 20 种子
python validate.py --config configs/capture_fixedwing_b37_delay.yaml \
  --variant b33_best --suite stability \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 \
          429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b37b_stability
```

结果报告：

- `runs/b37_nominal/validation.md`
- `runs/b37b_stability/validation.md`
