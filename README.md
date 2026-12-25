# 高速固定翼 1 m 球首次进入捕获

当前分支：`experiment/b30-fixedwing-guidance-ablations`  
当前版本：42.0.0

本分支只保留当前固定翼实验栈：AirLib 高速固定翼、100 m/s 目标、125 m/s 速度上限、10 km 场地、1 m 球首次进入、视觉/云台 FOV 与制导消融。

## 当前能力

- **目标**：100 m/s 固定翼目标；从巡航速度开始，包含 `retain / surge / turns / climb / mixed`。
- **追踪机**：AirLib 6-DOF 固定翼，T/W=2.0，初始 100 m/s，cap 125 m/s。
- **任务终止**：连续进入捕获球；B33 为 1.0 m（要求捕获时目标可见），B35 为 0.25 m（几何进入为主指标，另提供可见指标）。
- **干扰**：执行器延迟、gust/侧风、图像噪声、云台退化、初速/目标速度变化。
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
| **B33 早期减速 + 快伺服 + 前馈（1 m，可见）** | **150/150（100%，10 种子）** |
| **B35 PN + 25 cm 几何进入** | 240/300（80.0%，20 种子） |
| **B37 body-frame 滚转映射 + bank_gain1.8** | **296/300（98.7%，20 种子）** |
| B37 25 cm 可见进入 | 0/75（5 种子；按当前几何口径不要求） |
| B37-B 25 cm 8 场景综合 | 1985/2400（82.7%，20 种子） |
| **B38 pure PN 25 cm** | routine 180/180（100%），complex 77/120（64.2%），合计 257/300（85.7%） |
| **B37 augmented PN 25 cm** | routine 179/180（99.4%），complex 114/120（95.0%），合计 293/300（97.7%） |
| B38 + PPO 25 cm（5 种子） | 67/75（89.3%）；B38 pure PN 同批 66/75 |
| B37 + PPO 25 cm（5 种子） | 74/75（98.7%）；与 B37 持平 |
| **B39 long curriculum PPO** | 24 updates ×3 seeds；complex_hard 22.2%（PN 23.3%）；mixed_hard 5.3%（PN 4.0%，PPN 29.3%） |
| **B40 evasive + degraded vision PPO** | 32 updates ×3 seeds；evasive_degraded B37-PPO 24.4% vs PN 20.0%（+4.4 pp）；clean evasive 持平；active evasive B38 22.2% vs PPN 20.0% |
| **B41 fine experiments** | 20-seed B37 PN: evasive 50.0% (5-seed 60.0%), evasive_hard 8.3% (5-seed 13.3%), degraded 20.0%；residual-scale: full residual hurts hard, helps degraded；clean-trained PPO hard 7/45 vs mixed-trained 3/45 |
| **B42 expanded scenarios** | 36 条件 × 20 种子，B37-B 25 cm：5214/8160（63.9%）；core 69.9%、stress 55.6%；target120 11.3%、delay3 19.7%、yaw30 18.0% |
| gimbal + terminal | 61/75（81.3%） |
| gimbal + PP | 25/75（33.3%） |

当前最佳：
- **1 m**：**B33**（3D APN + 快伺服前馈 + 早期减速 + 云台预指向），主测试 150/150；扩展集 594/600。
- **25 cm**：**B37**（3D PN1.5 + body-frame 滚转映射 + bank_gain1.8 + 早期减速，几何进入），20 种子名义 **296/300（98.7%）**；25 cm 可见进入 0/75（按当前几何口径不要求）。B37-B 8 场景 20 种子综合 1985/2400（82.7%）；40 ms 延迟下 40.0%。
- **B36-A 重捕获**：20 种子 nominal 240/300，无增益；turn-back 防止飞出边界，但没有完成第二次捕获。
- **B36-B 延迟补偿**：20 种子 delay1 191/300、delay2 97/300，合计 288/600（B35 273/600），+15/600，瓶颈在内环指令延迟。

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

# B38 pure PN 常规/复杂机动（20 种子）
python -u validate.py --config configs/capture_fixedwing_b38_ppn.yaml \
  --variant b33_best --suite maneuver --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b38_maneuver_ppn

# 初始速度/加速能力（B37）
python -u validate.py --config configs/capture_fixedwing_b37.yaml \
  --variant b33_best --suite speed --seeds 429101 429102 429103 429104 429105 --out runs/b38_speed_pn

# B37 25 cm 名义（大样本）
python -u validate.py --config configs/capture_fixedwing_b37.yaml \
  --variant b33_best --suite nominal --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b37_nominal

# B37-B 多场景
python -u validate.py --config configs/capture_fixedwing_b37_delay.yaml \
  --variant b33_best --suite stability --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b37b_stability

# B36-A 目标丢失重捕获
python -u validate.py --config configs/capture_fixedwing_b36_reacquire.yaml \
  --variant b33_best --suite reacquire --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b36_reacquire

# B36-B 执行器延迟补偿
python -u validate.py --config configs/capture_fixedwing_b36_delay.yaml \
  --variant b33_best --suite delay --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b36_delay

# B35 25 cm 干扰稳定性（20 种子）
python -u validate.py --config configs/capture_fixedwing_b35.yaml \
  --variant b33_best --suite stability --seeds 429101 429102 429103 429104 429105 429106 429107 429108 429109 429110 429111 429112 429113 429114 429115 429116 429117 429118 429119 429120 \
  --out runs/b35_stability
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

训练残差 PPO（B37/B38 默认 fit 为 8 次更新；B39 课程配置为 24 次）：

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
- `configs/capture_fixedwing_b33.yaml`：1 m B33 完整算法配置。
- `configs/capture_fixedwing_b35.yaml`：25 cm B35 几何捕获配置。
- `configs/capture_fixedwing_b37.yaml`：B37 机体系滚转 + bank_gain1.8 的 25 cm 配置。
- `configs/capture_fixedwing_b37_delay.yaml`：B37-B 加延迟预测配置。
- `configs/capture_fixedwing_b38_ppn.yaml`：B38 传统纯比例导引（pure PN）配置。
- `configs/capture_fixedwing_b37_ppo_curriculum.yaml`：B37 augmented PN 基座的 PPO routine→complex 课程配置。
- `configs/capture_fixedwing_b38_ppn_ppo_curriculum.yaml`：B38 pure PN 基座的 PPO 课程配置。
- `configs/capture_fixedwing_b37_ppo_mixed.yaml`：B40 B37 基座、混合域 randomization 的 PPO 配置。
- `configs/capture_fixedwing_b38_ppn_ppo_mixed.yaml`：B40 B38 pure PN 基座的混合域 PPO 配置。
- `configs/capture_fixedwing_b37_delay.yaml`：B42 使用的当前最好 B37-B 25 cm 配置。
- `configs/capture_fixedwing_b36_reacquire.yaml`：B36-A 目标丢失重捕获配置。
- `configs/capture_fixedwing_b36_delay.yaml`：B36-B 执行器延迟补偿配置。
- `configs/capture_fixedwing.yaml`：B31/B32 基础配置。
- `follow/airlib.py`：FixedWingFleet Python bridge。
- `follow/fixedwing_motion.py`：100 m/s 目标生成器。
- `follow/scene.py`：相机模式、FOV、shadow 和 AirLib 场景。
- `follow/capture.py`：捕获任务、奖励、固定翼控制器与 PPO residual 接口。
- `follow/guidance.py`：3D LOS/PN/APN、垂直 PN、早期减速/闭合 taper。
- `follow/gimbal.py`：两轴伺服云台 PD + 前馈 + 限位。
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
- 25 cm 几何进入仅 80%（名义），目标 90 m/s/大 yaw/高初速更低；25 cm 可见进入为 0，尾追相机在目标越过后看不到目标。
- 25 cm 干扰 batch 中执行器延迟、1 px 噪声、初速/目标速度变化影响显著；40 ms 延迟仅 29.7%。
- B39 已做 24 updates × 3 seeds 的 routine→complex 课程训练；当前 PPO 仍未稳定超过解析 PN/PPN，见 BATCH39。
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
- [Batch35 · 25 cm 捕获、干扰与大批量稳定性测试](BATCH35.md)
- [Batch36 · 目标丢失重捕获与执行器延迟补偿](BATCH36.md)
- [Batch37 · 机体系滚转映射与 25 cm 95% 名义结果](BATCH37.md)
- [Batch38 · 纯比例导引、PPO 对比与初速/加速能力](BATCH38.md)
- [Batch39 · 多训练种子、复杂课程与混合困难场景 PPO 对比](BATCH39.md)
- [Batch40 · 综述约束下的主动目标、退化视觉与混合域 PPO](BATCH40.md)
- [Batch41 · 困难场景下 PPO 为何可能不如 PN：细化实验与机制](BATCH41.md)
- [Batch42 · 首次进入场景扩充与大批量性能验证](BATCH42.md)
- [累计结果与当前最好配置](RESULTS.md)
- [当前算法结构](ALGORITHM.md)
- [B35 25 cm 可视化](visuals/b35_25cm/)
- [B37 25 cm 可视化](visuals/b37_25cm/)

历史 Batch21–28 的旧四旋翼/8 m/s 代码和文档已从本分支清理；它们仍可通过 Git 历史恢复。
