# Batch28 · 高速四旋翼 50 m/s 目标、1 m 球首次进入捕获

## 范围

在 `experiment/b28-highspeed-capture` 新增一个独立的高速捕获基准：

- 目标是 50 m/s 巡航的预设轨迹，从静止平滑加速（`follow/fast_motion.py`）；
- 追踪机支持两个高速后端：Torch 6-DOF 模型和 AirLib 高速四旋翼（T/W≈3.5，最大推力约 34.5 N）；
- Torch 和 AirLib 模型在开环 65° 倾角、满推力下 15 s 内分别超过 90 m/s 和 102 m/s；
- 任务不是“保持目标后方 10 m”，而是**第一次进入目标 1 m 球体**即终止；
- 捕获检测用相对位置线段与球体求交，不是只在 50 Hz 离散点上检查距离；
- 奖励、终止语义和评估指标与旧的持续跟拍任务分开；
- 旧 8 m/s F7/AirLib 基准保持不变。

> 旧的 AirLib F450 仍用于 Batch21–27。`CaptureCampaign` 只接受带 `airframe.airlib_highspeed` 的 AirLib 机体，避免把 F450 误当成高速载具。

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

AirLib 高速后端（`native/airlib.cpp`）：

- 机体 0.18 × 0.12 × 0.03 m，臂长 0.20 m，20 cm 桨，12 kRPM；
- 总推力约 34.5 N，T/W≈3.5；
- 高速机体使用线性总推力动作、6 rad/s 体角速度缩放和 25/s 速率环；
- 阻力按流线/涵道高速机体的等效迎风面积处理（x 0.01868、y 0.02048、z 0.01868 m²），不使用暴露旋翼盘的高速垂直投影面积；
- Torch 与 AirLib 都使用同一套捕获控制器和 1 m 球判定。

控制器 `CaptureFlight`（`follow/capture.py`）是外层位置/速度捕获 + 姿态/推力矢量内环：

- 视觉误差和目标速度估计来自相机观测，不使用真实目标状态作为控制输入；
- 速度指令上限默认 68 m/s，给 70 m/s 失败线留 2 m/s 余量；
- 最大加速度指令 18 m/s²；
- 姿态/倾角安全包线为 80°；
- AirLib 生成力臂与阻力模型时使用精确的六面阻力补偿，Torch 使用各向同性阻力。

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
python batch28.py full --backend airlib --out runs/b28_airlib
python batch28.py full --device cuda:0
python -m unittest discover -s tests -v
```

输出写在 `runs/b28/<mode>/`：`manifest.json`、`episodes_*.csv`、`summary.csv`、`batch28_lite.zip`。`--out` 可改目录，`--seed` 可换单种子。

### 大规模 PPO

`configs/capture_highspeed.yaml` 中的 PPO 训练日程只有 2 轮 × 4 个 chunk（8 次更新），用于快速检查。正式大训练使用 `configs/capture_highspeed_ppo.yaml`：

- 训练 12 轮 × 8 个 chunk = **96 次 PPO 更新**；
- 每个训练段 20 s × 8 = 160 s；
- 每族 4 条训练轨迹；
- 训练结束后评估 `capture`、`best`、`last` 三个模型的完整测试集。

单种子启动：

```bash
cd /media/kaneki/5490675f-8f6a-4932-bae3-f457edde3ca0/wujiaqi/UAV_RF/code-dsh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate airsim
python -u batch28.py all \
  --backend airlib \
  --config configs/capture_highspeed_ppo.yaml \
  --train-seed 2801 \
  --out runs/b28_ppo_airlib_s2801
```

多种子：

```bash
for seed in 2801 2802 2803; do
  python -u batch28.py all \
    --backend airlib \
    --config configs/capture_highspeed_ppo.yaml \
    --train-seed "$seed" \
    --out "runs/b28_ppo_airlib_s${seed}"
done
```

AirLib 训练在 CPU 上运行，建议在 `tmux`/`screen` 中执行并把日志重定向到文件；不同训练种子使用不同的 `--out`，不要并发写同一个目录。若只需快速验证训练链路，改用默认 `configs/capture_highspeed.yaml`（8 次更新）。

## 本地验证结果

固定控制器、正式配置、0.25 px 观测抖动和两个新种子（428101、428102），每种后端 60 条捕获回合：

| 后端 | 捕获 | 捕获中位数 | 峰值速度 | 峰值倾角 | 超速 | 平均最小距离 |
|---|---:|---:|---:|---:|---:|---:|
| Torch 6-DOF | 60/60 | 10.64 s | 69.58 m/s | 79.62° | 0 | 0.994 m |
| AirLib 高速机体 | 60/60 | 10.29 s | 69.95 m/s | 75.70° | 0 | 0.992 m |

结果来自远程服务器的 `batch28.py full` / `--backend airlib`，不是 PPO 训练结果；运行目录本身按仓库策略没有提交。开环高速机体测试另外验证了平台在 65° 倾角、满推力下 15 s 内的速度：Torch 超过 90 m/s，AirLib 超过 102 m/s。

## 限制

- Torch 6-DOF 是受控替代模型；AirLib 高速机体也使用流线/涵道等效阻力、线性推力和简化旋翼前排模型，没有真实高速前进比推力衰减、桨叶失速或电池模型，不能当作真实高速四旋翼的飞控结论。
- AirLib 高速机体的阻力面不是暴露旋翼盘；若使用开桨/不同机体，需要重新做气动标定。
- 目标是预设点质量轨迹，没有目标自身动力学；目标从静止加速到 50 m/s，而不是一开始就以 50 m/s 巡航。
- 1 m 球首次进入不等价于进入后保持、同速或持续跟拍；当前任务在第一次进入时结束。
- 捕获控制器速度上限为 68 m/s；70 m/s 是失败线和平台能力线，不是每次捕获都会达到的速度。
- 没有训练曲线/PPO 大样本结果；本轮只给出了可复现的固定控制器捕获基准。
- 旧 Batch21–27 的 8 m/s 数据和该分支不能直接合并比较。
