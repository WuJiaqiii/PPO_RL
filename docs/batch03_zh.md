# 第三批实验 · 抗扰训练、逐样本复核与离线构图

在项目根目录运行。使用现有 PyTorch 环境、NumPy，绘图另需 matplotlib。权重目录默认是 runs，下面应有 scratch71/best_L2.pt 和 feedback71/best_L2.pt。若直接解压到项目根目录，所有飞行实验命令加 `--weights .`。新实验需使用新目录。输出含模型和大量逐样本轨迹，注意磁盘空间。

## 1. 复核原模型

```bash
python -m unittest discover -s tests -p test_batch03.py -v
python -u -m scripts.run_batch03 --mode replay --device cuda --out runs/b03_replay
python -m scripts.plot_batch03 runs/b03_replay
```

复用第二批 A0、A3、A8、种子 81001 至 81003、每批 128 样本、6 秒回合。请先对比同设备 Batch02 的逐种子指标，再归因。不同设备、软件版本或权重可能产生不同样本。本地 CPU 上 [原因表](batch03_cpu_reasons.csv) 和 [指标表](batch03_cpu_summary.csv) 显示 A8 的 scratch71 有 124 条仅末秒位置未达标、1 条速度越界。feedback71 有 22 条未稳定、3 条速度越界、2 条倾角越界。

- reasons.csv 分课程和模型统计。stable 为最后 50 帧均满足位置、速度、姿态代理量阈值且没有越界。unsettled 标明最后 50 帧未通过的项目。boundary 按首次触发条件记录，可同时触发多个阈值。heading_proxy 是旋转矩阵 R11 判据。
- A8_81001.csv 等为逐样本结果，含首次越界秒数、最大位置误差、速度、倾角、归一化动作 RMS 和轨迹路径。所有未通过样本、末端位置误差最大样本、稳定组末端误差中位样本各保存 NPZ。state 为原 Hold 的 13 维仿真观测，action 为四维归一化动作，R33、R11 为判据。第 i 行动作作用后状态时间为 (i+1)×0.02 秒。越界轨迹截止首次越界，汇总 RMSE 沿用原冻结计分规则。
- outcomes.png 及各模型 A8 图展示分组结果、典型和最差样本。轨迹按 NED 显示。

## 2. 同预算训练对照

```bash
python -m scripts.run_batch03 --mode train --plan --out runs/b03_train
python -m scripts.run_batch03 --mode train --smoke --device cuda --out runs/b03_smoke
python -u -m scripts.run_batch03 --mode train --device cuda --out runs/b03_train
python -m scripts.plot_batch03 runs/b03_train
```

中断后在原命令末尾追加 `--resume`，保持设备、种子和预算一致。每轮保存 latest.pt，恢复时按更新编号重建独立采样批次。已完成的评估任务按场景和种子跳过。恢复使用权重哈希和配置校验。进度按训练轮数和最终评估任务计数，ETA 在恢复或验证时会波动。smoke 只作接口验证。

|组别|初值|是否更新|
|---|---|---|
|scratch71、feedback71|旧 L2 权重|冻结|
|scratch|重新随机初始化|是|
|transfer_scratch|scratch71 权重|是|
|transfer_feedback|feedback71 权重|是|

默认训练种子 101、102、103，三路线共 9 次。迁移仅加载模型，重建优化器。训练种子针对本轮采样与优化，两条迁移路线各自只使用一个预训练来源。每轮重建 256 个并行环境采集 300 步，回合重置按 20%、40%、40% 抽取 A0、A3、A8；沿用定点奖励及越界规则。每组 120 次更新，合计 82,944,000 个决策步。可以用 `--seeds 101 --updates 20` 在独立目录做预实验。预算相同指本轮新增训练步数，不包含原模型训练成本。

每 10 轮及最后一轮用种子 91000 验证。依次优先越界率之和更低、最差课程稳定率更高、RMSE 之和更低。每次训练输出 train.csv、best.pt 和 latest.pt。selected.json 记录入选轮次。最终独立测试使用 93001 至 93003，所有组同时复评。by_seed.csv 保存原始指标，summary.csv 跨评估种子汇总，by_arm.csv 先对评估种子取平均再报告各路线的训练种子均值和样本标准差。单种子标准差留空。

建议首先核对 A0 无退化，再看 A3 稳态误差与 A8 越界次数。候选目标为三项均至少 95% 稳定、零观测越界。若没有模型通过，保留基线。不能将三个评估种子视为三个独立训练模型。短期 CPU 试跑采用 104 和 92001 至 92003，只验证流程，不纳入正式统计。

## 3. 离线视频构图

```bash
python -m scripts.run_batch03 --mode video --out runs/b03_video
python -m scripts.plot_batch03 runs/b03_video
```

固定 16:9 虚拟摄像机投影立方体类道具的 8 个角点，生成完整理想包围框。V0 静止，V1 平移与景深变化，V2 加入旋转，V3 缩小视场并扩大画面运动，可能出现原始画幅截断。25 fps，每片段 12 秒。固定框、逐帧裁剪、离线平滑、离线拟合四组使用相同素材。最后一组在种子 65000 上用含未来帧的九帧特征做岭回归，拟合离线平滑结果。测试用 66001 至 66003。全框坐标含越出画面的部分，属于理想标注。实验不提供实时控制或与飞行训练联动。

[video.csv 示例](batch03_video.csv) 中 source_visible 表示原始画幅完整可见比例，visible 表示裁剪后完整可见比例，visible_given_source 仅以原画幅完整可见的帧为分母。full_clip 为全程完整显示的片段占比。center_rms 和 jitter 延续第二批口径。输出还包含示例框轨迹、拟合权重和绘图命令生成的 video.png。
