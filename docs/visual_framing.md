# 单目视觉取景课程

本实验使用固定位置的虚拟相机。相机可在仿真台架上转动，画面中的对象是合作图形标记。旧课程的静止、直线、变速、曲线和留出题型映射为图形标记的角运动，配置的 `legacy` 字段记录来源。视觉课程的权重、任务评分和产物由独立入口管理。

## 课程

| 课程 | 内容 |
| --- | --- |
| `static_pan` | 静止标记，单轴居中 |
| `static_pan_tilt` | 静止标记，双轴居中 |
| `marker_linear` | 图形标记直线扫描 |
| `marker_variable` | 同类型标记变速 |
| `marker_curve` | 双轴曲线 |
| `marker_unseen`、`marker_unseen_noisy` | 冻结评估。使用留出运动类型，后者叠加检测抖动与丢帧 |

晋级由每关的开发集成功率门槛决定。单回合成功要求同时满足居中占比和检测可见率。参数见 [visual_framing.yaml](../configs/visual_framing.yaml)。达到轮次预算而无法晋级时，报告的 `training_status` 为 `gate_not_met`，并记录已通过的关卡。冻结评估覆盖全部配置关卡，包括尚未通过的关卡。

## 模型与对照

- Actor 的输入由最近三帧的归一化图像偏移和有效标志组成。仿真只通过检测接口向 Actor 提供这些值。
- 非对称 Critic 读取当前仿真状态，包括台架姿态与角速度、标记状态、动作与运动阶段等上下文。对称组让 Critic 读取与 Actor 相同的检测输入。PPO 的采样、rollout 和下一帧价值估计分别使用各自的数据流。
- 图像居中 PD 使用检测位置及有效帧之间的变化。训练每轮采集混合策略访问状态的 PD 标签，用独立 Adam 拟合 Actor，然后采集新的在策略 PPO 轨迹。冻结评估也在相同种子上运行 PD。
- 每轮保存 `latest.pt`。日志和评估写入对应输出目录，包含 `run.log`、`progress.json`、`report.html`、`comparison.json` 和配对逐回合 JSON。

## 运行

```bash
bash run.sh visual-framing train --out runs/visual_smoke --smoke

CUDA_VISIBLE_DEVICES=0 bash run.sh visual-framing train \
  --device cuda --seed 71 --critic asymmetric --out runs/visual_asym_71
CUDA_VISIBLE_DEVICES=0 bash run.sh visual-framing train \
  --device cuda --seed 71 --critic symmetric --out runs/visual_sym_71

bash run.sh visual-framing evaluate \
  --checkpoint runs/visual_asym_71/latest.pt --out runs/visual_asym_71_eval
```

在同一环境中用原训练命令加 `--resume` 可以重启到最近一轮检查点。冒烟会以短回合遍历课程，报告的晋级列表为空。正式报告中的 `passed` 才是达到阈值的课程。

## 离线检测接口

输入 JSONL，每行一帧。有效检测用与相机内参配套、去畸变后的图像像素坐标，时间戳单位为秒，严格递增。

```jsonl
{"timestamp_s": 0.0, "valid": true, "u_px": 319.8, "v_px": 241.0}
{"timestamp_s": 0.05, "valid": false}
```

```bash
bash run.sh visual-framing detections --input frames.jsonl
```

命令输出归一化偏移和有效标志。越界检测视为无效。检测接口供离线数据检查，训练和评估使用固定位置的仿真相机。
