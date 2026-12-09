# 三维场地与预设参考课程

`reference-envelope` 在 **3 km × 3 km** 的水平场地和 **30–130 m** 的高度带内运行。XY 坐标范围为 ±1500 m，Z 使用向上为正的高度。飞行侧采用三维一阶运动学仿真，默认水平速度模长上限 2.0 m/s、垂直速度幅值上限 0.7 m/s。场地尺度与单条航线长度分别记录。

| 课程 | 用途 |
| --- | --- |
| `center_hover` | 验证场地中心的三维定点 |
| `east_line` | 在场地东区跟随 10 m 预设直线 |
| `west_altitude_change` | 在西区验证 5 m 高度变化 |
| `curved_waypoints` | 跟随 54 秒的预设多段三维路线 |
| `edge_lower_hold` / `edge_upper_hold` | 留出评估，检查靠近水平边界及高度带上下端时的表现 |
| `long_mixed_reference` | 80 秒留出路线，混合水平转向、高度变化和仿真取景扰动 |

每关使用预设航点插值。配置验证会检查航点和初始随机位置是否位于边界内。飞行评分综合水平容差、高度容差、终点误差和越界事件。仿真记录越界轨迹以供分析，发生越界的回合计为失败。PD 教师和飞行 Actor 均使用本体状态及预设参考。

联合模式增加已有视觉 Actor 和图像 PD 的冻结对照。虚拟相机的合成底座扰动由模拟导航运动产生，标记运动独立生成。程序逐种子校验同一飞行方法在两种相机方法下的轨迹哈希。视觉侧报告可见率、边缘余量和连续丢失时间。

## 运行

```bash
bash run.sh reference-envelope train \
  --smoke --out runs/envelope_smoke

CUDA_VISIBLE_DEVICES=0 bash run.sh reference-envelope train \
  --device cuda --seed 71 --out runs/envelope_71

CUDA_VISIBLE_DEVICES=0 bash run.sh reference-envelope evaluate \
  --device cuda --checkpoint runs/envelope_71/route.pt \
  --out runs/envelope_eval_71

CUDA_VISIBLE_DEVICES=0 bash run.sh reference-envelope evaluate \
  --device cuda --checkpoint runs/envelope_71/route.pt \
  --camera-checkpoint runs/visual_asym_71/latest.pt \
  --out runs/envelope_joint_71
```

训练用开发种子晋级，冻结评估使用另一组种子。加 `--resume` 并使用原参数和输出目录，可以从最近完整轮次继续。每个输出目录包含日志和进度报告。冻结评估还有 `comparison.json` 与 `paired/`。

配置位于 [reference_envelope.yaml](../configs/reference_envelope.yaml)。指标对应预设路线的合成仿真，速度上限与三维姿态、推力和空气动力学验证属于不同层次。
