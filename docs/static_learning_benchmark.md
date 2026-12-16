# 独立固定点学习基准

本模块是无量纲单轴抽象点的稳定性学习实验，不是无人机动力学仿真器。没有 CTBR、相机、真实飞行目标、飞控接口、模型检查点导出或原16关训练连接。只用于验证学习流程，不用于实际飞行。原有训练器和离线安全评分器均不修改。

## 实验

`configs/static_learning_benchmark/experiments.json` 包含9种配置，每种3个独立随机种子。各次运行均新建网络和优化器。两阶段分别使用较窄和较宽的隐含阻尼分布；仅在当前阶段开发集稳定率达标且无越界时进入下一阶段。稳定定义为最后10个采样时刻同时满足固定点误差和速度阈值；所有数值为无量纲，不能解释为米或米每秒。评价随机数与训练分离，最终对已访问阶段分别使用留出种子重新评估。

| 配置 | 目的 |
|---|---|
| pure_ppo | 纯 PPO |
| bc_only | 教师轨迹监督拟合 |
| bc_ppo | BC 后独立 on-policy PPO |
| dagger_only | DAgger-style 混合轨迹模仿 |
| dagger_ppo | 混合轨迹模仿和独立 PPO |
| asymmetric | 隐含阻尼仅供 Critic 使用 |
| norm_off | Actor/Critic 公共观测尺度改变 |
| critic_pretrain | 在 bc_ppo 基础上用教师回报预训练 Critic |
| effort_off | 移除抽象动作平方成本 |

注意：dagger 系列每轮只使用新采集的混合轨迹，并未实现完整 DAgger 历史数据聚合。PPO 为独立简化实现，固定探索方差、全批次更新，未使用原仓库 PPO 模块。观测尺度对照不是运行均值方差归一化。不同奖励配置的累计回报不可直接比较，应比较统一定义的稳定率、RMSE、越界率和动作平方均值。开发集门控不构成实际飞行安全保证。各组预算是轮数相同而非严格等计算量；需要多种子统计，不能仅凭冒烟测试得出算法优劣。

## 启动

从仓库根目录执行，需 PyTorch：

```bash
python -m unittest discover -s tests -p test_static_learning_benchmark.py -v
python scripts/run_static_learning_benchmark.py --config configs/static_learning_benchmark/experiments.json --out runs/static_learning_smoke --smoke
python -u scripts/run_static_learning_benchmark.py --config configs/static_learning_benchmark/experiments.json --device cuda --out runs/static_learning_full
```

输出目录必须不存在。每个配置、种子生成一个 JSON，含开发集逐轮数据、最终留出评估、课程状态及实际配置。不会保存模型参数；未提供断点恢复。CPU 可用 `--device cpu`；CUDA 路径尚未实测。此模块的测试通过不能证明原飞行训练器正确，也不能证明单目视觉控制有效。
