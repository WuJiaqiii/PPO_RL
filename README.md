# 高速固定翼 1 m 球首次进入捕获

当前分支：`experiment/b30-fixedwing-guidance-ablations`  
当前版本：34.0.0

本分支只保留当前固定翼实验栈：AirLib 高速固定翼、100 m/s 目标、125 m/s 速度上限、10 km 场地、1 m 球首次进入、视觉/云台 FOV 与制导消融。

## 当前能力

- **目标**：100 m/s 固定翼目标；从巡航速度开始，包含 `retain / surge / turns / climb / mixed`。
- **追踪机**：AirLib 6-DOF 固定翼，T/W=2.0，初始 100 m/s，cap 125 m/s。
- **任务终止**：连续进入 1 m 球；首次进入即成功，不是持续跟随。
- **相机**：`world`（世界 +X）、`body`（机头固定）、`gimbal`（理想目标跟踪）、`gimbal_servo`（有角速率/角加速度/限位的伺服云台）。
- **制导**：PD、PP、PN、APN、APN-terminal；Batch31 起 APN 默认含 3D 垂直 PN。
- **PPO**：基线 + 残差 PPO；当前最优解析基线后再训练。
- **诊断**：`shadow` 真值几何模式、FOV margin、visible fraction、失败标签。
- **验证**：`validate.py` 输出 Wilson CI 的逐条件报告；B33 主测试 150/150，扩展集 594/600（99.0%）。
- **可视化**：`visualize.py` 输出 3D 轨迹动图、终端相对轨迹、速度/过载曲线、合成第一人称相机视频和总览 dashboard。

## 当前最佳结果

5 个测试种子、75 回合：

| 组合 | 捕获 |
|---|---:|
| world + APN 3D | 45/75（60.0%） |
| gimbal + APN 3D | **69/75（92.0%）** |
| gimbal_servo + APN 3D（B31） | 59/75（78.7%） |
| gimbal_servo + feedforward（B32） | 63/75（84.0%） |
| gimbal_servo fast + feedforward（B32） | 65/75（86.7%） |
| **B33 早期减速 + 快伺服 + 前馈** | **150/150（100%，10 种子）** |
| gimbal + terminal | 61/75（81.3%） |
| gimbal + PP | 25/75（33.3%） |

当前最佳解析组合：**B33：3D APN + gimbal_servo fast/feedforward + 早期减速 100 m/+8 m/s + 云台预指向（主测试 150/150；扩展集 594/600）**。B34 的系统消融没有发现超过 B33 的稳定算法增量，B34 作为结构、验证与可视化版本发布。极端条件（目标 90 m/s、初始 120 m/s 的 native60、大初始 yaw）仍未达到 95%。

## 安装与构建

仓库根目录使用 Python 3.10+：

```bash
python -m pip install -e .
bash build_airlib.sh
```

`build_airlib.sh` 默认从 `../AirSim/AirLib` 读取 AirLib 头文件；可用 `AIRSIM_ROOT` 指定路径。当前 AirLib 模型只需要 `native/airlib.cpp` 中的 fixed-wing 批处理接口。

## 运行

统一的消融入口是 `batch30.py`：

```bash
python batch30.py --list-variants
```

关键命令：

```bash
# B33 主测试
python -u batch30.py full \
  --config configs/capture_fixedwing_b33.yaml \
  --variant b33_best \
  --out runs/b33_main \
  --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110

# 扩展条件
python -u batch30.py full \
  --config configs/capture_fixedwing_b33.yaml \
  --variant stress_init120 \
  --out runs/b33_rich_final \
  --seeds 429101 429102 429103 429104 429105
```

验证与可视化：

```bash
# Wilson 置信区间套件验证
python -u validate.py --suite rich --seeds 429101 429102 429103 429104 429105

# 单回合可视化（会生成 3D 动图、速度/过载曲线、相机视频）
python -u visualize.py \
  --config configs/capture_fixedwing_b33.yaml \
  --variant b33_best --seed 429101 --family turns --profile ideal --depth 150 \
  --out runs/b34_visuals/turns_ideal150
```

示例产物：[visuals/turns_ideal150](visuals/turns_ideal150/)，总览见 [dashboard.png](visuals/turns_ideal150/dashboard.png)，相机视频见 [camera.mp4](visuals/turns_ideal150/camera.mp4)。

训练残差 PPO（当前 fit 为 8 次更新，正式训练前调整配置中的 `fit`）：

```bash
python -u batch30.py all \
  --variant e3_ppo_apn \
  --train-seed 3001 \
  --out runs/b31_e3_s3001 \
  --seeds 429101 429102 429103 429104 429105
```

输出目录：

```text
runs/b31/e2_gimbal_apn/full/summary.csv
runs/b31/e2_gimbal_apn/full/episodes_*.csv
runs/b31/e2_gimbal_apn/full/batch30_lite.zip
```

## 测试

```bash
python -m unittest discover -s tests -q
```

本地无 AirLib 构建时，AirLib 相关测试会跳过；在 SSH 服务器执行 `bash build_airlib.sh` 后应全部运行。

## 主要文件

- `ALGORITHM.md`：当前算法结构、数学、模块与限制。
- `batch30.py`：统一消融/训练入口。
- `validate.py`：Wilson CI 验证套件。
- `visualize.py` / `follow/visualize.py`：单回合遥测、3D/曲线/相机视频与 dashboard。
- `configs/capture_fixedwing_b33.yaml`：B33 完整算法配置。
- `configs/capture_fixedwing.yaml`：B31/B32 基础配置。
- `follow/airlib.py`：FixedWingFleet Python bridge。
- `follow/fixedwing_motion.py`：100 m/s 目标生成器。
- `follow/scene.py`：相机模式、FOV、shadow 和 AirLib 场景。
- `follow/capture.py`：捕获任务、奖励、固定翼控制器与 PPO residual 接口。
- `follow/train_capture.py`：PPO 训练/选模。
- `follow/ppo.py`、`follow/plant.py`、`follow/io.py`：网络、状态与读写。
- `follow/config.py`、`follow/schedule.py`：配置校验与课程日程。
- `native/airlib.cpp`：固定翼 AirLib 模型。
- `tests/test_capture.py`：当前栈测试。
- `visuals/turns_ideal150/`：B34 示例可视化产物。

## 当前限制

- 云台目标跟踪仍由真值目标驱动；还没有真实 YOLO/目标丢失/图像延迟/遮挡链路。
- 没有 CBF/NMPC 硬 FOV 约束；当前以相机模式、伺服云台、FOV 指标/奖励和 shadow 为主。
- 当前终端 `apn_terminal` 比纯 APN 差；下一轮应优先修终端切换。
- 当前没有真实控制面、失速、推进动态和实机验证；峰值倾角约 59°、速度 125 m/s 已接近当前包线。
- 当前 PPO 仍是短训练 smoke，不应据此判断 RL 上限。
- 当前相机视频是由相机姿态、焦距、目标尺寸和云台角生成的合成投影，不是 Unreal/TurboPixel 图像。
- 当前过载是速度有限差分比力；示例回合峰值约 6.1 g，尚无结构载荷限制器。
- 目标 90 m/s、初始 120 m/s 的 native60、大 yaw 初始角仍是未解决的压力工况。

## 文档

- [Batch29 · AirLib 高速固定翼基础](BATCH29.md)
- [Batch30 · 制导、相机与 FOV 消融](BATCH30.md)
- [Batch30 正式结果](BATCH30_RESULTS.md)
- [Batch31 · 3D APN、真实云台与终端结果](BATCH31.md)
- [Batch32 · 伺服云台前馈与快响应伺服](BATCH32.md)
- [Batch33 · 早期减速、扩展条件与 95%+ 主测试](BATCH33.md)
- [Batch34 · 算法结构、验证补全与可视化](BATCH34.md)
- [当前算法结构](ALGORITHM.md)

历史 Batch21–28 的旧四旋翼/8 m/s 代码和文档已从本分支清理；它们仍可通过 Git 历史恢复。
