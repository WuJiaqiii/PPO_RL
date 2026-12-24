# 高速固定翼 1 m 球首次进入捕获

当前分支：`experiment/b30-fixedwing-guidance-ablations`  
当前版本：33.0.0

本分支只保留当前固定翼实验栈：AirLib 高速固定翼、100 m/s 目标、125 m/s 速度上限、10 km 场地、1 m 球首次进入、视觉/云台 FOV 与制导消融。

## 当前能力

- **目标**：100 m/s 固定翼目标；从巡航速度开始，包含 `retain / surge / turns / climb / mixed`。
- **追踪机**：AirLib 6-DOF 固定翼，T/W=2.0，初始 100 m/s，cap 125 m/s。
- **任务终止**：连续进入 1 m 球；首次进入即成功，不是持续跟随。
- **相机**：`world`（世界 +X）、`body`（机头固定）、`gimbal`（理想目标跟踪）、`gimbal_servo`（有角速率/角加速度/限位的伺服云台）。
- **制导**：PD、PP、PN、APN、APN-terminal；Batch31 起 APN 默认含 3D 垂直 PN。
- **PPO**：基线 + 残差 PPO；当前最优解析基线后再训练。
- **诊断**：`shadow` 真值几何模式、FOV margin、visible fraction、失败标签。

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

当前最佳解析组合：**B33：3D APN + gimbal_servo fast/feedforward + 早期减速 100 m/+8 m/s + 云台预指向（主测试 100%）**。剩余失败主要集中在 `turns` 和 `mixed`，终端模式暂时不如直接 APN。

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

- `batch30.py`：统一消融/训练入口。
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

## 当前限制

- 云台目标跟踪仍由真值目标驱动；还没有真实 YOLO/目标丢失/图像延迟/遮挡链路。
- 没有 CBF/NMPC 硬 FOV 约束；当前以相机模式、伺服云台、FOV 指标/奖励和 shadow 为主。
- 当前终端 `apn_terminal` 比纯 APN 差；下一轮应优先修终端切换。
- 当前没有真实控制面、失速、推进动态和实机验证；峰值倾角约 59°、速度 125 m/s 已接近当前包线。
- 当前 PPO 仍是短训练 smoke，不应据此判断 RL 上限。

## 文档

- [Batch29 · AirLib 高速固定翼基础](BATCH29.md)
- [Batch30 · 制导、相机与 FOV 消融](BATCH30.md)
- [Batch30 正式结果](BATCH30_RESULTS.md)
- [Batch31 · 3D APN、真实云台与终端结果](BATCH31.md)
- [Batch32 · 伺服云台前馈与快响应伺服](BATCH32.md)
- [Batch33 · 早期减速、扩展条件与 95%+ 主测试](BATCH33.md)

历史 Batch21–28 的旧四旋翼/8 m/s 代码和文档已从本分支清理；它们仍可通过 Git 历史恢复。
