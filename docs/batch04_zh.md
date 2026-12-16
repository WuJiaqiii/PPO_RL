# Batch04 定点精度、连续扰动与合成视频构图

从仓库根目录运行。飞行模块限定为单机固定参考点。视频模块独立处理合成画面，裁剪结果不进入飞行模块。所有阈值仅用于仿真对照。

## 准备

沿用 Batch03 的 PyTorch、NumPy 和 matplotlib 环境。仅生成分屏视频时需要 Pillow 和带 libx264 的 ffmpeg。请使用可信的原始权重。默认从以下相对路径加载五个文件。

```text
runs/scratch71/best_L2.pt
runs/feedback71/best_L2.pt
runs/b03_train/transfer_scratch_101/best.pt
runs/b03_train/transfer_feedback_102/best.pt
runs/b03_train/transfer_feedback_103/best.pt
```

若目录结构相同但根目录不同，给飞行命令加 `--weights /path/to/results`。视频命令无需这些权重。新实验输出目录应不存在。

```bash
python -m unittest discover -s tests -p test_batch04.py -v
python -m scripts.run_batch04 --mode all --plan --out runs/b04
python -u -m scripts.run_batch04 --mode all --smoke --device cuda --out runs/b04_smoke
```

## 方案一 · 一次运行全部对照

```bash
set -o pipefail
python -u -m scripts.run_batch04 --mode all --device cuda --render --out runs/b04 2>&1 | tee b04.log
python -m scripts.plot_batch04 runs/b04
```

不需要 MP4 时删掉 --render。全批次依次运行 15 次定点训练、33 个评估组合、10 个视频场景。每轮 256 个环境 × 300 个决策步，默认 60 轮，共 69,120,000 个新增决策步。P5 不需要额外训练。进度按更新轮次、评估组合和视频场景计数，共 943 步。每个阶段耗时不同，ETA 只是粗估。

中断后重复原命令并加 --resume。会核对配置、设备及输入权重哈希，按已保存更新轮次恢复，跳过完整的飞行评估项。视频实验采用固定种子重新生成。若 ffmpeg 不可用，可删掉 --render 再恢复。调整训练预算、试验方法或种子请使用新目录。

## 方案二 · 分阶段运行

单独评估原模型、只执行视觉实验、先跑小规模训练分别使用下列命令。已选方案一时无须重复。

```bash
python -u -m scripts.run_batch04 --mode audit --device cuda --out runs/b04_audit
python -m scripts.plot_batch04 runs/b04_audit
python -u -m scripts.run_batch04 --mode video --render --out runs/b04_video
python -m scripts.plot_batch04 runs/b04_video
python -u -m scripts.run_batch04 --mode train --device cuda --seeds 204 --updates 10 --eval-seeds 94003 --cases 0 1 9 --out runs/b04_pilot
python -m scripts.plot_batch04 runs/b04_pilot
```

仅正式飞行训练与综合评估用 --mode train，不带上述缩减参数。--arms P0 P1 P3 可以选择子集，P5 随 P0 自动生成。--n 控制评估样本数，默认 128。--long-seconds 120 可延长 R10。若只改变评估参数也应保留原实验目录，避免覆盖已有结果。旧的 Batch03 入口继续可用。

## P 系列 · 消融设计

默认统一从 feedback71 初始化，换起点可指定 --base transfer_scratch_101 等五个基线名之一。迁移模型仅加载权重，重建优化器。每种方法使用相同的三个训练种子 201、202、203 和相同的 Batch03 混合定点任务分布。每回合 20% 基础、40% 持续扰动、40% 联合扰动。R02 至 R08 主要用于检验不同扰动条件，未把全部评估场景直接放入训练。

|编号|唯一主要变化|
|---|---|
|P0|原 MLP 继续训练，作为同预算基线|
|P1|追加有限幅的累计位置误差，新增映射从零初始化。属于积分特征 PPO，不是固定参数 PID|
|P2|追加最近四帧观测，含当前帧，线性读取历史|
|P3|GRU 编码同样的四帧窗口。每个窗口独立编码，不跨回合保留记忆|
|P4|在原奖励上增加小误差区间位置代价|
|P5|复用 P0 的候选模型，仅改变验证集排序|

P0–P4 验证排序依次为越界率总和较低、最差课程稳定率较高、总 RMSE 较低。P5 同样首先比较越界，稳定率达到 95% 后优先末秒平均误差，最后再比较稳定率。若 P0 和 P5 入选轮次相同，其结果应相同。P5 不代表独立训练。每十轮及最后一轮在 R00、R01、R09 用 95001、64 样本和 6 秒回合验证。建议先核对 R00 保持能力，再比较 R01 和 R10 的末秒误差、R09 越界次数和稳定率。三次训练均使用同一个预训练来源。

## R 系列 · 复评

测试种子默认 96001、96002、96003。同一轮评估各模型共享环境样本和噪声。固定 50 Hz 决策与 1 kHz 积分。R00–R09 为 10 秒，R10 默认 60 秒。R00、R01、R09 对应原 A0、A3、A8 的条件，时域和种子已改变，不宜直接比较历史百分比。

|编号|场景|
|---|---|
|R00|原 L2 初始扰动|
|R01|持续水平等效加速度|
|R02|周期 3 秒的正弦扰动|
|R03|时间相关随机扰动|
|R04|位置与速度观测噪声|
|R05|观测延迟两帧|
|R06|阻力及执行器响应变化|
|R07|持续扰动加观测噪声|
|R08|持续扰动加观测延迟|
|R09|大初始扰动、参数变化、持续与短时扰动、噪声和延迟叠加|
|R10|延长 R01，检验持续偏差|

- by_seed.csv 为原始记录，summary.csv 对评估种子取均值，by_arm.csv 在此基础上对训练种子求均值与样本标准差。单种子标准差留空。exit_count 在汇总表中为每批平均次数，计数总和请查 by_seed.csv。
- stable 沿用末秒连续位置、速度和姿态达标且无越界。pass5 为未越界且最后一帧位置误差不超过 5 cm。time1cm、time2cm、time5cm、time10cm 为累计阈值的时间占比，越界后均不计入达标。
- final_m、tail1_m、tail5_m、tail10_m 分别为终点与最后若干秒平均误差。P50、P90、P95、P99 为各批终点误差分位数。越界后按首次越界状态冻结计分，bias_n/e/d 只统计未越界样本。时长不足时相应指标留空。
- NPZ 记录首样本位置轨迹、各样本末端误差和首次退出时间（-1 表示无退出），以及全批逐时刻均值。需要原始逐失败样本诊断仍使用 Batch03 replay。
- 各训练目录有 train.csv、latest.pt 和按方法命名的入选权重，P5.pt 位于 P0 目录。selected.json 记录入选轮次。绘图脚本按存在的数据生成 summary.png、by_arm.png、learning.png、long_hold.png、video_summary.png。

## V 系列 · 合成视频后期构图

固定虚拟镜头投影三维道具的理想外接框，含出画部分。V10–V19 分别为水平、垂直、变速、圆周、正弦、8 字、螺旋、随机平滑曲线、连续模式切换、长时切换。每个场景 3 个种子 × 64 段，25 FPS，通常 12 秒，V19 为 60 秒。视频模式在 CPU 上运行。

比较逐帧裁剪、五帧均值、GRU、PPO 选择裁剪滤波方式、离线全序列平滑。GRU 用离线平滑作监督，评估时只读过去和当前帧。PPO 只选择画面裁剪滤波方式。offline 使用未来帧。两种学习方法使用单次固定训练序列，V19 仅评估。未使用真实 RGB 相机、检测网络或飞控接口。

video.csv 和 video_summary.csv 分别记录逐种子和汇总结果。source 表示原画幅完整可见率，visible 表示裁剪后完整可见率，conditional 只以原画幅完整可见帧为分母。complete 为整段完整可见比例，longest_s 是每段最长连续完整可见时间的均值。center_rms 和 jitter 分别评价居中和抖动。editor_train.csv 记录拟合损失及裁剪奖励。V*.npz 存首个样本的标注框与裁剪中心。--render 生成 V18.mp4 六格示意视频，道具用椭圆与投影框表示。
