# 预设航线和相机取景的联合仿真

这是 `visual-framing` 的后续实验。飞行 Actor 在定高的水平运动模型中完成预设参考。视觉 Actor 使用已有单目检查点控制虚拟转台。联合场景通过由仿真导航速度生成的合成底座偏差来检验飞行和取景同时发生时的表现。

## 三个入口

| 入口 | 内容 | 可查看的结果 |
| --- | --- | --- |
| `flight` | 独立训练参考航线 Actor，依次评估悬停、预设直线和预设曲线。航点 PD 只从预设参考与模拟本体状态产生示范 | 容差内时间占比、终点误差、航线 RMS、晋级门槛 |
| `evaluate` | 比较飞行 Actor／航点 PD 与视觉 Actor／图像 PD 的四个组合 | 联合、飞行和取景成功率，检测可见率、边缘余量和连续丢失时间 |
| `replay` | 从离线真实或模拟检测 JSONL 计算画面覆盖 | 可见时间、边缘余量达标时间、最长未观测时长和采样间隔异常 |

联合评估逐种子比较两个相机控制方法下的导航轨迹哈希。飞行 Actor 的输入是预设轨迹误差、本体速度、预设参考速度和进度。画面中的图形标记和检测结果属于独立的取景输入。正式联合评估使用冻结检查点，每个课程和组合使用相同场景种子。

取景奖励的旧训练实验仍可以作为冻结权重的来源。联合评估用可见率、边缘余量达标率和连续丢失时间定义成功，允许镜头中的目标偏离正中心。中心偏差 P95 是辅助指标。配置见 [joint_framing.yaml](../configs/joint_framing.yaml)。

## 启动

已有 `runs/visual_asym_71/latest.pt` 时，可直接作为视觉检查点。

```bash
bash run.sh joint-framing flight --out runs/joint_flight_smoke --smoke
bash run.sh joint-framing evaluate --smoke \
  --flight-checkpoint runs/joint_flight_smoke/flight.pt \
  --camera-checkpoint runs/visual_asym_71/latest.pt \
  --out runs/joint_eval_smoke

CUDA_VISIBLE_DEVICES=0 bash run.sh joint-framing flight \
  --device cuda --seed 71 --out runs/joint_flight_71
CUDA_VISIBLE_DEVICES=0 bash run.sh joint-framing evaluate \
  --device cuda --flight-checkpoint runs/joint_flight_71/flight.pt \
  --camera-checkpoint runs/visual_asym_71/latest.pt \
  --out runs/joint_eval_71
```

飞行训练每轮保存检查点。用原参数和输出目录加 `--resume` 从最近一轮重启。正式输出的晋级课程可从 `progress.json` 读取。冒烟结果用于检查流程。

## 实拍检测回放

使用原视觉检测契约。每行给出严格递增的 `timestamp_s` 和布尔 `valid`。有效检测提供去畸变后的 `u_px`、`v_px`，并使用与视觉 YAML 对应的内参及图像尺寸。建议保留未检测帧，以准确计算丢失时长。

```bash
bash run.sh joint-framing replay --input frames.jsonl --out runs/joint_detector_replay
```

回放按相邻时间戳加权。超过配置中 `replay_max_gap_s` 的延长部分计为未观测。单帧数据只统计帧指标。该入口进行离线评估。

每项输出目录包含 `run.log`、`progress.json` 和 `report.html`。联合评估另写 `comparison.json` 和 `paired/`，回放另写 `replay.json`。
