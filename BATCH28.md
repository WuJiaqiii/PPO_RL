# Batch28 · 高速四旋翼 50 m/s 目标、1 m 球首次进入捕获

## 范围

在 `experiment/b28-highspeed-capture` 新增一个独立的高速捕获基准：

- 目标是 50 m/s 巡航的预设轨迹，从静止平滑加速（`follow/fast_motion.py`）；
- 追踪机是一个新的 6-DOF 高速四旋翼模型，T/W=3.5，最大推力 34.335 N，阻力系数 0.00372；
- 追踪机在开环 65° 倾角、满推力下 15 s 内速度可超过 90 m/s（`tests/test_capture.py` 有验收）；
- 任务不是“保持目标后方 10 m”，而是**第一次进入目标 1 m 球体**即终止；
- 捕获检测用相对位置线段与球体求交，不是只在 50 Hz 离散点上检查距离；
- 奖励、终止语义和评估指标与旧的持续跟拍任务分开；
- 旧 8 m/s F7/AirLib 基准保持不变。

> 当前高速机体是 Torch 6-DOF 模型，不是 AirLib F450。`CaptureCampaign` 会显式拒绝 `backend: airlib`，避免把 F450 误当成高速载具。旧的 AirLib F450 仍用于 Batch21–27。

## 任务和代码路径

### 目标轨迹

`follow/fast_motion.py` 生成 `retain / surge / turns / climb / mixed` 五类轨迹：

- 目标速度 `speed = 50 * (1 - exp(-t / 5))`，约 10 s 后接近 50 m/s；
- 从静止开始，兼容 `rest` 和 `matched` 两种追踪机初速；
- 纵向、横向、垂直加速度均限制在高速四旋翼可跟随的量级；
- 轨迹长度按 120 s 时长设计，配置世界为 20 km × 10 km × 1 km。

### 新高速四旋翼

`configs/capture_highspeed.yaml` 的 `airframe`：

| 参数 | 值 |
|---|---:|
| 悬停推力 | 9.81 m/s² |
| 最大推力 | 34.335 m/s²（T/W=3.5） |
| 推力动作跨度 | 24.525 m/s² |
| 阻力系数 | 0.00372 |
| 质量 | 1.0 kg |
| 速率时间常数 | 0.04 s |
| 推力时间常数 | 0.04 s |
| 体角速度限幅 | 6 rad/s |

控制器 `CaptureFlight`（`follow/capture.py`）是外层位置/速度捕获 + 姿态/推力矢量内环：

- 视觉误差和目标速度估计来自相机观测，不使用真实目标状态作为控制输入；
- 速度指令上限默认 68 m/s，给 70 m/s 失败线留 2 m/s 余量；
- 最大加速度指令 15 m/s²；
- 姿态/倾角安全包线为 80°。

### 捕获任务

- `gap: 0`，目标中心就是制导点；
- `capture.radius_m: 1.0`；
- `capture_mode` 是连续线段求交；进入后 `capture=True`，`bad=False`；
- 捕获与同 tick 的近距失败采用成功优先，但成功要求当前目标可见、未越界、未超速、姿态未越界；
- 捕获后不再使用 50 帧确认或 300 s 保持判据；
- 评估在捕获后停止更新该 lane 的峰值速度/最小距离等统计；
- 目标观测默认叠加 0.25 px 的高斯中心抖动，宽高和真值评分保持精确。

### 奖励

旧奖励的固定 `+1`、10 m 后方误差和 `success_300` 保持判据不能用于本任务。`CaptureCampaign.transition()` 使用：

- 距离减少量（m/s）乘 `progress_weight=0.02`，上限 ±80 m/s；
- 每步时间成本 `0.002`；
- 动作平方惩罚 `0.005`；
- 姿态平方惩罚 `0.001`；
- 捕获成功 `+50`；
- 失败 `-20`（捕获不算 `bad`）。

PPO 使用 `CaptureLearner`（`follow/train_capture.py`）：

- `capture` 和 `bad` 都终止 episode；
- 成功捕获不参与 bootstrap，也不记作失败；
- 日志记录 `capture_rate`；
- 选模按捕获率、捕获耗时、最小距离排序。

## 运行

```bash
python batch28.py pilot        # 1 seed, 2 个轨迹族, 40 s
python batch28.py full         # 正式配置的固定控制器
python batch28.py train        # 训练并评估 capture/best/last
python batch28.py all          # 训练、评估、打包
python batch28.py eval         # 从 runs/b28/train/training/state.pt 评估，输出到 runs/b28/eval/
python batch28.py full --device cuda:0
python -m unittest discover -s tests -v
```

输出写在 `runs/b28/<mode>/`：`manifest.json`、`episodes_*.csv`、`summary.csv`、`batch28_lite.zip`。`--out` 可改目录，`--seed` 可换单种子。

## 本地验证结果

固定控制器、正式配置和两个新种子（428101、428102），60 条捕获回合：

| 指标 | 结果 |
|---|---:|
| 捕获 | 60/60 |
| 捕获时间中位数 | 12.69 s |
| 峰值速度 | 69.60 m/s |
| 峰值倾角 | 77.31° |
| 最大累计超速 | 0 s |
| 平均最小距离 | 0.995 m |

这是 `batch28.py full` 的本地结果，不是 PPO 训练结果；运行目录本身按仓库策略没有提交。开环高速机体测试另外验证了平台在 65° 倾角、满推力下 15 s 内速度超过 90 m/s。

## 限制

- 高速机体是 Torch 6-DOF 受控模型，没有 AirLib 的旋翼分配/电机饱和/高速前进比推力衰减；不能把它当作真实高速四旋翼的飞控结论。
- 目标是预设点质量轨迹，没有目标自身动力学；目标从静止加速到 50 m/s，而不是一开始就以 50 m/s 巡航。
- 1 m 球首次进入不等价于进入后保持、同速或持续跟拍；当前任务在第一次进入时结束。
- 捕获控制器速度上限为 68 m/s；70 m/s 是失败线和平台能力线，不是每次捕获都会达到的速度。
- 没有训练曲线/PPO 大样本结果；本轮只给出了可复现的固定控制器捕获基准。
- 旧 Batch21–27 的 8 m/s 数据和该分支不能直接合并比较。
