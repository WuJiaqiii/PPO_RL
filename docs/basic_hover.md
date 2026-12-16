# 独立单机固定高度验证与学习

本实验只使用当前仓库 `pursuit_rl/simulation/torch_backend.py` 中的单机物理积分函数 `TorchPursuitBatch._pursuer_step`，不实例化原目标任务环境，不调用其 reset/step，不加载 Course 19 的归档动力学。完整状态仍包括位置、速度、旋转矩阵、机体角速率、推力及执行器响应；坐标系为 NED。每次 50 Hz 策略决策进行 20 次 1 ms 积分和安全检查，失败状态冻结。当前物理路径没有风和传感器延迟，参数为独立测试值，不代表真实机型。

只训练固定高度任务的一个有界推力调整通道；三轴角速度命令恒为零，初始姿态水平。Actor 不学习姿态恢复、横向位置保持、导航、视觉或目标跟踪。旋转动力学仅用于独立物理回归验证。无模型导出或与原16关课程的连接。固定参考高度为10 m。课程0使用小高度扰动，课程1同时加入初始垂向速度扰动。课程晋级要求开发集稳定率达标且无失败；独立留出集同时评估零推力调整基线。PPO 为独立简化的固定方差全批次版本，不修改原 `learning/ppo.py`。每次新建网络及优化器；未实现 BC、DAgger、非对称价值网络或断点恢复。

## 运行

从仓库根目录运行（需 PyTorch）：

```bash
python -m unittest discover -s tests -p test_basic_hover.py -v
python -m scripts.run_basic_hover --config configs/basic_hover/experiment.json --device cpu --out runs/basic_hover_smoke --smoke
python -u -m scripts.run_basic_hover --config configs/basic_hover/experiment.json --device cuda --out runs/basic_hover_71 --seed 71
```

输出目录必须不存在。`result.json` 包含各轮开发集及最终留出集的稳定率、违规率、高度 RMSE、物理积分计数、零推力调整基线和课程状态。冒烟测试采用极短时域，仅验证接口，不能证明悬停性能。正式预算也需实际验证，不保证达标。固定阶段失败条件为高度误差超过1 m、速度超过1 m/s或倾角超过10°；均为示例仿真验证限制，不代表实际飞行安全认证。稳定率要求最后最多25个决策时刻高度误差和垂向速度绝对值均不超过0.1（SI），且无失败。冻结后的状态仍计入固定时域 RMSE。没有导出策略权重。

## 已验证范围

本地 CPU 使用从远程提交 b6c0ed9 转录的三个积分相关函数进行隔离测试；不等同于完整仓库测试。CUDA 和归档 Course 19 仿真器未执行验证。远程运行需使用实际 `torch_backend.py`。旧有学习基准、报告工具及交会训练器保持原状。
