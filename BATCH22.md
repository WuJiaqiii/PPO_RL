# Batch22 · AirSim AirLib 动力学迁移

同一仓库，基线提交 `9aed86d`。服务器开发分支 `experiment/b22-airlib` 位于 `UAV_RF/code-b22`。原工作树 `UAV_RF/code` 保留 Batch21 环境和历史权重。合并前先检查配对报告，再将开发分支合回主实验分支。后续用提交或标签固定批次，权重和结果单独归档。不要将 AirSim 源码、二进制或 runs 复制进 Git。

## 在服务器运行

```bash
cd /media/kaneki/5490675f-8f6a-4932-bae3-f457edde3ca0/wujiaqi/UAV_RF/code-b22
source ~/miniconda3/etc/profile.d/conda.sh
conda activate airsim
bash batch22.sh all --smoke
python -m unittest discover -s tests -v
```

AirLib 在 CPU 进程内执行，无需启动 Blocks、Docker 或连接 41451。现有服务器已编译。重建用 `bash build_airlib.sh`，默认查找相邻的 `../AirSim/AirLib`（验证版本 1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41），可设置 AIRSIM_ROOT。需要 g++、Eigen 3，优先使用 build/eigen 或系统头文件，缺失时在 build 内下载并解包 Ubuntu libeigen3-dev，不安装系统包。更换 AirSim 或 Eigen 后手动重建并换 OUT。不要在同一进程并发调用多个物理线程，AirLib 时钟是进程全局对象。

## 先复测冻结策略

```bash
BACKEND=torch bash batch22.sh transfer
bash batch22.sh transfer
python compare22.py runs/b22/torch/pilot runs/b22/airlib/pilot
bash batch22.sh pack
```

默认 pilot 用 419101、每类 1 个样本、10 类、静止与匹配初速度、native 60 m 和 ideal 250 m，共每个控制器 40 回合。接近 150 s，跟拍 30 s，15 s 切换 shifted 阻力。训练缩为 1 轮、2 个 10 s 片段。短流程 smoke 只检查管线。transfer 从 `../code/runs/b21/full/training` 读取 best.pt、last.pt，可用 `--source 目录` 替换，绝不续写旧优化器。历史 best 为第 0 次更新，last 为第 96 次。

## 正式批次

```bash
PROFILE=full BACKEND=torch bash batch22.sh transfer
PROFILE=full bash batch22.sh transfer
python compare22.py runs/b22/torch/full runs/b22/airlib/full
PROFILE=full bash batch22.sh all
```

前两条用于隔离后端差异，最后一条从头训练 AirLib 残差 PPO、验证选模、配对评估并打包。只希望在 AirLib 复现训练流程时，可单独执行最后一条。模式还包括 baseline（只测 F7-start）、train、eval、pack。两侧 Batch22 统一 CPU 以匹配初始化和噪声序列，旧的 `bash run.sh` 仍可运行 GPU Torch。full 直接使用 configs/follow.yaml（4 种子、每类 8 样本、8 组观测与距离、两种起步、240 s 接近、120/300 s 跟拍），每次三模型测试共 15,360 个回合。训练沿用三阶段 12 轮共 96 次片段更新。正式批次计算量大，建议用 tmux，按相同命令从已完成的轮或种子恢复。禁止同时写同一输出目录。

结果在 `runs/b22/{airlib,torch}/{smoke,pilot,full}/`，含 manifest.json、training、transfer、eval、baseline（按实际执行模式生成）。compare22.py 校验配置、软件、控制器摘要和场景键，生成 transfer/paired_backends.csv，差值为 AirLib 减 Torch，缺失指标保留为空。固定控制器比较可加 --kind baseline。比较后再 pack 或 all 以将配对表收入 batch22_lite.zip，权重需另外保留。更换参数用独立目录，如 `OUT=runs/b22/calm bash batch22.sh transfer --wind-mps 0`。

## 模型与限制

- 复用原轨迹、初始姿态、静止或匹配速度、延迟缓冲、理想稳定相机检测框、F7-start、奖励、终止、PPO 和统计。无 Unreal 图像、场景碰撞或 SimpleFlight。Blocks 另作验证，当前安装的 RPC 不支持 simSetKinematics。
- 原生 C++ 使用 AirSim 的 FastPhysicsEngine、RotorActuator、Environment、SteppableClock。每个样本独立刚体、时钟和电机状态。20 × 1 ms 对应 50 Hz 控制。采用 GenericQuad 尺寸、1 kg 标称质量、0.2275 m 机臂，质量变化计入中心机体惯量。每次起步预旋 100 ms，位姿和速度保持不变。
- 自定义角速度内环增益 16/s，经四旋翼分配矩阵及逐电机饱和。归一化总推力 a 映射为 9.81 + 3a + (span − 3)a³ N，负半轴 span 为 9.81，正半轴为四电机可用总推力减 9.81。观测保留原归一化尺度。旧策略在大动作时会经历不同响应。
- 阻力以原 drag / 0.10 缩放六面气动参数。原随机噪声和阵风波形之和乘 --wind-mps（默认 4）成为 NED 横向风速，按相对气流施力，不再额外叠加速度。此系数是实验假设，非实测标定。load 表示原高阻力轨迹，质量倍率按原抽样，不能解释为特定实际载荷。
- 跨后端差异同时涉及推力范围、气动、风、惯量及内环。用实机数据标定前不作实飞性能结论。配对时比较同一批次 CPU 重跑的冻结权重，不能直接把历史 CUDA 报表当作逐回合配对样本。
