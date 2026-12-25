# Batch42：固定翼首次进入任务场景扩充与大批量性能验证

版本：42.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`

## 1. 目标

不再强制做 PN/PPO 对比，聚焦原始固定翼目标跟踪/首次进入任务：

- 主任务：**25 cm 几何首次进入**；
- 当前最好控制器：**B37-B**（body-frame bank + bank_gain1.8 + delay compensation + 原 B37 PN1.5/早期减速）；
- 原有场景：routine/complex/evasive、初速、延迟、噪声、gimbal、混合；
- 本轮：增加目标机动族、初速/目标速度、初始姿态、环境与混合 hard，20 种子大批量验证，并做性能分析/代表性可视化。

## 2. 场景扩充

### 2.1 新目标机动族

| family | 说明 |
|---|---|
| `weave` | 连续中等幅度蛇形侧向 + 小幅垂向 |
| `break` | 单次大幅 break turn + 垂直脱离，之后保持 |
| `pop` | 单次 pop-up/dive + 小幅侧向 |

原有：`retain`、`surge`、`turns`、`climb`、`mixed`、`evasive`。

### 2.2 新增/扩展条件

- 初速：60/80/100/120/125 m/s；
- 目标速度：80/100/110/120 m/s；
- 执行器延迟：20/40/60 ms；
- 图像噪声：1/2 px；
- 风：10/20 m/s；gust；
- gimbal rate/gain 退化；
- 初始 roll/pitch/yaw；
- 初始偏移 2x；
- mixed combo/hard/high、complex_hard、evasive_degraded/hard、weave/break/pop_hard。

### 2.3 大规模 suites

- `b42_core`：20 条件；
- `b42_stress`：16 条件；
- 每个条件 20 测试种子，25 cm，B37-B；
- 总 **36 条件 × 20 种子 = 720 条件-种子**，8160 个 episode。

## 3. 大批量结果

### 3.1 总览

| Suite | 捕获/总数 | 捕获率 |
|---|---:|---:|
| b42_core | 3313/4740 | **69.9%** |
| b42_stress | 1901/3420 | **55.6%** |
| **合计** | **5214/8160** | **63.9%** |

### 3.2 Core 条件结果（20 种子）

| 条件 | 捕获率 | 中位时间 s | 主要失败 |
|---|---:|---:|---|
| nominal | 98.7% | 8.54 | position:3, bounds:1 |
| routine | 99.4% | 8.50 | position:1 |
| complex | 95.0% | 8.70 | position:5, bounds:1 |
| evasive | 50.0% | 9.33 | position:22, bounds:7, speed:1 |
| weave | 85.0% | 8.56 | position:7, bounds:2 |
| break | 60.0% | 8.33 | speed:9, bounds:7, position:7, timeout:1 |
| pop | 80.0% | 8.46 | bounds:6, position:4, speed:2 |
| init60 | 67.3% | 13.01 | bounds:40, position:51, timeout:6, speed:1 |
| init80 | 99.7% | 11.38 | position:1 |
| init120 | 77.0% | 7.86 | position:53, bounds:16 |
| init125 | 64.0% | 10.30 | position:82, bounds:18, speed:8 |
| target80 | 58.0% | 7.14 | position:126 |
| target110 | 89.7% | 16.46 | timeout:13, bounds:6, position:7, speed:5 |
| target120 | 11.3% | 40.06 | timeout:225, speed:40, position:1 |
| delay1 | 82.3% | 8.50 | position:45, bounds:8 |
| delay2 | 40.0% | 8.31 | position:124, bounds:53, timeout:3 |
| delay3 | 19.7% | 8.26 | position:130, bounds:97, speed:7, timeout:7 |
| noise1 | 84.7% | 8.50 | position:40, bounds:6 |
| noise2 | 60.7% | 8.46 | position:94, bounds:23, speed:1 |
| gimbal_low | 98.7% | 8.54 | position:3, bounds:1 |

### 3.3 Stress 条件结果（20 种子）

| 条件 | 捕获率 |
|---|---:|
| wind10 | 93.3% |
| wind20 | 82.7% |
| gust | 90.7% |
| roll20 | 98.7% |
| pitch20 | 92.0% |
| yaw30 | 18.0% |
| offset2 | 94.7% |
| mixed_combo | 17.3% |
| mixed_hard | 9.3% |
| mixed_high | 15.7% |
| complex_hard | 20.0% |
| evasive_degraded | 25.0% |
| evasive_hard | 6.7% |
| weave_hard | 10.0% |
| break_hard | 11.7% |
| pop_hard | 13.3% |

## 4. 性能分析

### 4.1 当前控制器强的区域

- nominal/routine/complex：95–99.4%；
- init80、gimbal_low：98.7–99.7%；
- 风/阵风、roll20、pitch20、offset2：82.7–98.7%；
- weave/pop：80–85%；
- 说明 B37-B 对几何捕获、常规机动、初速略低、风/姿态扰动有较强鲁棒性。

### 4.2 主要性能瓶颈

按影响排序（粗略）：

1. **目标速度域**：target120 11.3%（timeout 225、speed 40）；target80 58.0%（position126）；
2. **初始速度域**：init60 67.3%（bounds40、position51）、init125 64.0%、init120 77.0%；
3. **执行器延迟**：delay1 82.3%、delay2 40.0%、delay3 19.7%；
4. **初始航向**：yaw30 18.0%；
5. **图像噪声**：noise1 84.7%、noise2 60.7%；
6. **强规避/break**：evasive 50.0%、break 60.0%；hard 版本 6.7–13.3%；
7. **组合混合**：mixed_combo 17.3%、mixed_hard 9.3%、mixed_high 15.7%、complex_hard 20.0%。

### 4.3 失败模式

- **target120**：timeout 为主（225/300），速度包线（speed 40）；
- **target80**：position 为主（126/300）；
- **delay2/3**：position + bounds 同时高；
- **init60**：bounds + position，早期低初速带来的能量/几何问题；
- **evasive/break/evasive_hard**：position/bounds/speed 混合；
- **yaw30**：初始航向导致 position/bounds。

### 4.4 难度分层

- **易**：nominal/routine/complex/init80/gimbal → 95–99%；
- **中**：weave/pop/target110/delay1/noise1/init120 → 77–90%；
- **难**：evasive/break/init60/init125/target80/noise2 → 50–67%；
- **极难**：delay2/delay3/yaw30/mixed/complex/evasive/weave/break/pop hard、target120 → 6–40%。

### 4.5 关键观察

- **gimbal_low 对几何首次进入几乎无影响**（98.7%），因为主任务不要求捕获瞬间可见，gimbal 主要是视觉/跟踪辅助；
- **目标速度极端**比初始速度更致命；
- **延迟与噪声**是单调劣化轴；
- **初始 yaw30** 是未充分考虑的新瓶颈；
- **新机动族**不是统一难度：weave/pop 比 break/evasive 更易；
- 20 种子下大量硬条件只有个位数捕获，说明当前 B37-B 还有明显边界。

## 5. 代表性可视化

见 [visuals/b42_visual](visuals/b42_visual)：

| 场景 | seed/family/profile | 捕获 | 时间 s | 最小距离 m | 最大载荷 g | 最大倾角 |
|---|---|---|---:|---:|---:|---:|
| weave | 429101/weave/ideal150 | 是 | 8.28 | 0.117 | 3.35 | 48.9° |
| break | 429101/break/native60 | 是 | 7.88 | 0.159 | 2.75 | 21.0° |
| break_hard | 429101/break/native60 | 是 | 7.90 | 0.154 | 5.72 | 36.4° |
| weave_hard | 429101/weave/native60 | 是 | 46.72 | 0.241 | 11.40 | 63.8° |
| evasive_degraded | 429101/evasive/ideal150 | 是 | 7.60 | 0.243 | 9.48 | 48.3° |
| init60 | 429101/retain/native60 | 是 | 12.02 | 0.223 | 2.03 | 14.5° |

说明：

- `weave`、`break`、`break_hard` 展示了新机动族下的一次相对干净的首入；
- `weave_hard` 是长时间 stress 捕获（46.72 s），载荷/倾角较高；
- `evasive_degraded` 展示噪声+延迟+gimbal 退化下仍能几何进入；
- `init60` 展示低初速加速后的进入过程；
- 失败样本（如 mixed_hard、yaw30 的某些种子）保留在目录中作为困难场景对照。

## 6. 性能图表

- [condition_rates.png](visuals/b42_report_all/condition_rates.png)
- [failure_modes.png](visuals/b42_report_all/failure_modes.png)
- [capture_times.png](visuals/b42_report_all/capture_times.png)
- [report.md](visuals/b42_report_all/report.md)
- [summary.csv](visuals/b42_report_all/summary.csv)

## 7. 结论与下一步

### 结论

1. B37-B 在 clean/常规/中等初速/风/姿态/offset/weave/pop 下接近可用；
2. 新场景暴露的瓶颈集中在 **目标速度域、初始速度/航向、延迟、噪声、break/evasive、组合 hard**；
3. 25 cm 几何任务下 gimbal 退化影响很小，后续优化应优先速度规划/初始条件/延迟，而不是继续加视觉复杂度；
4. 本轮没有做 PN/PPO 强制对比；结果以 B37-B 25 cm 几何任务为主。

### 下一步

- 目标速度自适应 early-approach / 相对闭合规划（target80/120）；
- 初始低速/高速的能量管理（init60/125）；
- 初始航向/姿态对齐；
- delay2/3 的内环补偿；
- noise2 目标状态滤波；
- yaw30 / mixed hard 的鲁棒性；
- 保留 B33 1 m 作为早期尺度参考；后续做 1 m/25 cm 双尺度扩展验证。
