# 三维定点悬停实验

保留旧 run_basic_hover.py 及原仿真模块。新入口只模拟单机固定点，不接摄像头、移动目标或实机。需要 Python 3.10+、PyTorch 2.1+ 和 PyYAML，出图还需 numpy 与 matplotlib。

## 快速验证与正式运行

每次新实验和独立评估选择未使用过的目录。以下命令在项目根目录执行。

```bash
python -m unittest discover -s tests -p 'test_position_hold.py' -v
python -m scripts.run_position_hold --out runs/smoke --smoke --init scratch
python -u -m scripts.run_position_hold --config configs/basic_hover/position_check.json --out runs/check
python -u -m scripts.run_position_hold --device cuda --init feedback --seed 71 --out runs/feedback71
python -u -m scripts.run_position_hold --device cuda --init scratch --seed 71 --out runs/scratch71
python -m scripts.plot_position_hold runs/feedback71
```

默认 512 环境，每次采集 128 步，300 次更新共 19,660,800 个环境决策步。每轮打印总体进度和预计剩余时间。短验证配置用 64 环境、5 轮更新，保留每回合 6 秒。smoke 仅 0.24 秒，不用于判断性能。默认 feedback 将线性反馈写入可训练权重。scratch 将线性权重置零，使用随机网络，无教师。两者均仅使用 PPO 损失训练。正式训练尚未验证收敛。没有 GPU 时使用 --device cpu。

## 恢复和复评

```bash
python -u -m scripts.run_position_hold --resume --device cuda --out runs/feedback71 --updates 400
python -m scripts.run_position_hold --eval runs/feedback71/latest.pt --out runs/reeval
```

续训使用同一设备类型和原配置，updates 是累计轮数。每次验证原子写入 latest.pt，同时按稳定率、失败率、位置 RMSE 依次选择各级 best_L*.pt。上次保存后未写入检查点的轮次会重跑。复评可指定已生成的任意一级最佳模型。仅加载自己生成的可信检查点。

## 训练与评估定义

固定参考 NED (0,0,-10) m。1 kHz 积分，50 Hz 决策，每次决策结束检查位置误差超过 2 m、速度超过 2 m/s、R33 小于 0.866 或 R11 小于 0.7 等失败条件。未做步内连续越界检查。L0/L1/L2 初始各轴位置误差上界分别 0.08/0.25/0.55 m，初速度、旋转向量、执行器时间常数同步随机化。默认每 10 轮验证，连续两次稳定率至少 90% 且零失败晋级。

Actor 读取三轴位置误差、速度、三个旋转矩阵元素、机体角速率和归一化推力偏差。Critic 额外读取两个执行器时间常数。四维高斯采样后经 tanh 限幅。GAE 区分失败与时间截断。优势标准化，按小批次更新。train.jsonl 记录每轮奖励、失败次数、策略损失、价值误差、近似 KL 和定期验证。holdout.json 对最终策略、训练前模型、零调整指令使用相同的独立初始样本。零调整对应悬停推力和零角速率。每级默认 128 个样本。

稳定要求无失败且最后 1 秒三维位置误差和速度模长均小于 0.1，姿态代理量 (R32,-R31,R21) 的模长小于 0.087。RMSE 为全时域三维位置误差均方根，失败后按首次失败状态计分。trace_L*.csv 记录各级首个样本，失败后忽略动作列。position.png 仅展示首个样本。示例数据在单独提供的 PositionHold_PPO.zip 内的 examples/position_hold 下，real_cpu 为默认配置限制两轮，course_cpu 为五轮课程检查。两者均采用反馈初值，不能证明纯 PPO 从零收敛。
