# 固定参考点飞行离线报告

此模块只处理一架飞行器在一个固定参考点实验中已经记录的数据；不提供仿真环境、训练、动作生成、模型迁移或运动飞行器跟踪。复用 `audit_static_flight.py` 的评分规则，不修改原训练器和课程。所有评价限于采样数据，不构成真实飞行安全认证。

## 依赖

Python 3.9+、Matplotlib；如需 MP4，还需要 Pillow 和系统 FFmpeg（含 libx264）。

## 输入

沿用 `configs/static_flight_audit/hover.json` 和 `docs/static_flight_audit.md` 的固定参考点 JSON 格式。每个样本可额外包含 `"actor_action": [0,0,0,0]`（四维已记录归一化动作，所有样本均须提供或均不提供）。动作仅用于绘图和统计，不会被执行。所有位置和速度使用相同坐标系与 SI 单位。

可选的相机帧清单 `frames.json` 是数组，每个元素形如 `{"time_s": 0.0, "path": "frames/000000.png"}`。所有帧须为清单所在目录下的独立单帧图片，尺寸相同，时间戳按指定 FPS 均匀分布（误差不超过帧周期的 1%），首尾覆盖轨迹时段（允许一帧的边界差）。程序不补帧、不生成虚拟图像，不保证输入帧确实来自 Actor；来源须由采集程序证明。MP4 为重编码回放，不是未经压缩的原始数据。未提供帧时不会生成视频。

## 启动

在仓库根目录：

```bash
python -m unittest discover -s tests -p test_static_flight_report.py -v
python scripts/report_static_flight.py \
  --config configs/static_flight_audit/hover.json \
  --trace traces/hover.json \
  --out runs/static_flight_report/hover_01
```

如存在实际记录的连续相机帧，可另外添加 `--frames-manifest traces/frames.json --fps 20`。实际帧率须与记录匹配。可使用 `--expected-hz 1000` 统计已记录采样间隔偏离情况（容差 1%）；这不是对物理积分频率的验证，也不改变评分器通过条件。

输出目录必须是新目录。退出码 0 代表记录通过现有评分阈值；1 代表未通过但报告生成成功；异常可能留下部分文件，只有 `metrics.json` 存在才说明报告完整生成。输入缺失或非法时不会伪造实验数据。

## 输出

- `metrics.json`：配置与轨迹哈希、固定参考点评分、采样 P95、首末及最大状态指标、安全违规、采样频率及可选动作变化统计；有视频时另含帧清单哈希和帧数。
- `trace.csv`：原有状态、派生指标及可选动作列。
- `trajectory_3d.png`：等比例三维位置轨迹与固定参考点。
- `time_series.png`：位置误差、速度、倾角及推力比曲线与阈值。
- `recorded_actions.png`：可选四通道记录动作曲线。
- `camera_recording.mp4`、`frames_used.csv`：可选记录相机画面视频、原帧时间戳和 SHA-256。

P95 使用采样点 nearest-rank，非时间加权分位数。达标时间比例及最长达标时间只累计两端样本都符合全部阈值且无超限采样间隔的区间；不能证明两个采样时刻之间始终安全。动作变化是每相邻采样点的归一化 L2 差，不是物理单位的变化率。推力比并非真实气动过载。

当前代码没有新增任何训练器、相机采集器或实际飞行实验结果；测试中的静止轨迹和色块图片仅为合成测试夹具。
