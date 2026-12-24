# Batch34：算法结构整理、验证补全与可视化

版本：34.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（统一分支，未新建）

## 1. 本轮结论

B33 主算法在 10 个测试种子上已经是 **150/150（100%）**，在 8 条件、5 种子的扩展集上是 **594/600（99.0%）**。本轮的下一步算法候选均未显示稳定增益，因此**没有用未验证的改动替换 B33**；B34 作为结构、验证、可视化版本发布。

当前主算法仍是：

> **B33 = 3D APN + gimbal_servo fast/feedforward + 早期减速（100 m / +8 m/s）+ 云台预指向**

算法数学和代码结构见 `ALGORITHM.md`。

## 2. 下一步算法候选的系统消融

| 候选改动 | 结果 | 结论 |
|---|---|---|
| 机身系方位辅助 `bearing_gain` 0.2/0.5/1.0 | 名义 15/15；yaw30 为 10/10/10/9，基线 10 | 无增益，保留默认 0 |
| 初始超速拉起减速 `overspeed_climb_rad=0.1` | 1 种子 init120 13→14；但 5 种子 init120 67/75，低于 B33 的 69/75；名义仍 75/75 | 不稳定，拒绝 |
| 接近段闭合时间递减 `approach_closing_time_s=5/10/20` | 名义 14/14/13（基线 15/15） | 变差，拒绝 |
| approach margin 8→10/12 | 名义 75/75 不变；中位 8.52→8.50 s；margin14 降到 74/75 | 无实质增益，保留 8 |
| `fov_assist_gain` / `apn_terminal` / `terminal_speed_control` | B31/B32 已显示无稳定增益 | 保持默认关闭 |

这些候选的代码仍以默认关闭的可选开关保留，便于以后复现消融；B33 配置不启用它们。

## 3. 算法结构整理

新增 `ALGORITHM.md`，描述：

1. 任务/坐标系/观测与相机投影；
2. 图像目标框与目标速度/加速度估计；
3. 3D APN 与垂直 PN；
4. 早期减速规划；
5. 固定翼 bank/pitch/throttle/rate 控制器；
6. 伺服云台 PD + 前馈 + 限位；
7. 1 m 球捕获判定；
8. PPO 与解析基线的关系；
9. 配置、批量入口、验证与可视化模块。

主配置 `configs/capture_fixedwing_b33.yaml` 保持不变；`BATCH33.md` 记录主结果。

## 4. 验证补全

### 4.1 新入口 `validate.py`

```bash
python validate.py --suite nominal --seeds 429101 429102 429103 429104 429105
python validate.py --suite rich --seeds 429101 429102 429103 429104 429105
python validate.py --suite hard --seeds 429101
```

输出：

- `validation_rows.csv`：逐回合记录；
- `validation.json`：每个条件的比率、Wilson 95% CI、中位捕获时间、失败原因；
- `validation.md`：表格汇总。

### 4.2 当前验证结果

主测试（B33，10 种子、150 回合）：

> **150/150 = 100.0%**，Wilson 95% CI 97.5–100.0%。

扩展集（5 种子，8 条件，600 回合，B34 新入口实际运行）：

| 条件 | 结果 | 中位捕获 |
|---|---:|---:|
| nominal | 75/75 | 8.52 s |
| target110 | 75/75 | 16.20 s |
| init80 | 75/75 | 11.12 s |
| init120 | 69/75（92.0%） | 7.48 s |
| roll20 | 75/75 | 8.52 s |
| pitch20 | 75/75 | 8.62 s |
| offset2 | 75/75 | 8.56 s |
| wind10 | 75/75 | 8.52 s |
| **合计** | **594/600 = 99.0%** | — |

Wilson 95% CI（合计）约 97.8–99.5%。扩展集仍以真实伺服云台、早期减速、0.25 px 抖动运行。

极端条件仍低于 95%，不应混入主结论：

- 目标 90 m/s：11/15（1 种子筛选）；
- 初始 yaw 30°：10/15（1 种子）；
- 初始 yaw 60°：0/15（1 种子）；
- 初始速度 120 m/s 主要失败在 `native 60 m` 的高速近距起点，当前 69/75。

## 5. 可视化补全

### 5.1 新入口 `visualize.py`

```bash
python visualize.py \
  --config configs/capture_fixedwing_b33.yaml \
  --variant b33_best \
  --seed 429101 --family turns --profile ideal --depth 150 \
  --out runs/b34_visuals/turns_ideal150
```

示例产物位于 `visuals/turns_ideal150/`。

### 5.2 输出内容

- `trajectory3d.gif` / `trajectory3d.mp4`：
  - 左：整体 3D 目标/追踪机轨迹；
  - 右：终端相对轨迹（±15 m 裁剪，带 1 m 捕获球）；
  - 目标、追踪机、捕获时刻标记。
- `speed.png`：全程追踪机/目标/期望速度 + 距离曲线；
- `load_factor.png`：全程比力总过载、法向过载、侧向过载；
- `camera.mp4` / `camera.gif`：合成第一人称相机主视角，带目标框、FOV、云台角、速度、距离和捕获状态；
- `camera_contact.png`：均匀时间采样接触表；
- `dashboard.png`：3D、相机、速度、过载总览；
- `telemetry.csv`：逐 50 Hz 步长的遥测；
- `summary.json`：捕获、最小距离、峰值速度/过载/倾角、FOV 等。

### 5.3 关键说明

- **相机视频不是 Unreal 图像**：AirLib 后端是 headless 的，`camera.mp4` 是由相机姿态、焦距、0.3 m 目标、云台角和可见性生成的**合成相机投影**，画面带 `synthetic camera projection` 标注；
- **过载**是 AirLib 速度有限差分得到的比力 `|a - g|/g`，并分解到机体系；不是实机加速度计；
- 示例回合：`seed=429101, turns, ideal150`，捕获时间 8.36 s，最小距离 0.924 m，峰值比力约 6.12 g，峰值倾角约 54.8°，目标全程可见；
- 当前没有结构/载荷限制器，峰值 6.1 g 是下一轮值得处理的工程问题。

## 6. 当前文件

新增/主要：

- `ALGORITHM.md`：完整算法结构；
- `BATCH34.md`：本文件；
- `validate.py`：验证入口；
- `visualize.py`：单回合可视化入口；
- `follow/visualize.py`：记录/渲染实现；
- `visuals/turns_ideal150/`：示例产物；
- `tests/test_capture.py`：增加 Wilson 验证测试。

## 7. 下一步

1. **高初速 native60**：从 120 m/s 起步时更早减速/能量管理，同时避免拉起减速损害南向/转向；
2. **慢目标 90 m/s**：专用接近速度与云台后半球处理；
3. **大 yaw 初始角**：初始航向对齐/转弯控制；
4. **相机延迟、丢帧、遮挡**：给云台/控制器加入真实延迟并测试预测补偿；
5. **过载限制**：根据本版载荷曲线设计结构限制；
6. **PPO**：在 B33 解析基线上做多训练种子，不用 PPO 替代已验证的解析控制。
