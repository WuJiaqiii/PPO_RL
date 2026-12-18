# Batch09 检测框尺寸偏差鲁棒性

保持 Batch07/08 的 13 维策略输入、理想稳定相机、已知方形目标尺寸、2 m 期望拍摄间距与原始评价标准。只改传给策略的检测框宽高，不改真实几何、可见性、退出判定和奖励。这里只研究仿真低速跟拍。

## 1. 优先复核旧模型

在仓库根目录使用原 PyTorch 和 NumPy 环境。第一条运行单元测试，第二条在 Batch08 归档中提取原始 F4/F5 代表轨迹并合成检测误差，第三条用冻结的模型跑闭环。把路径换成实际目录。原始结果压缩包通常不含权重。

```bash
python -m unittest discover -s tests -p test_batch09.py
python -u -m scripts.run_batch09 --archive batch08_results.zip --out runs/b09_replay
python -u -m scripts.run_batch09 --weights runs/b08/mixed_25_801/stage4.pt --device cuda --out runs/b09_frozen
```

可指定 --cases F4 --profiles clean small large jitter combined unseen --seeds 139001。正式比较要对 801、802、803 使用不同输出目录，预先固定比较组。默认闭环为每种子 64 回合，种子 139001–139003、30 秒。每个场景四个方法共用初态、运动、扰动和检测噪声。metrics.csv 记录每种子指标。轨迹 CSV 只保留 combined 第一个样本的真值投影。--resume 接续相同配置，--smoke 缩小规模检查接口。

回放中的宽高来自原始理想投影，不含真实检测误差。每个场景只取各模型各评估种子保存的第一条轨迹。分数是宽高均值相对真实尺寸的偏差、绝对偏差及其 P95，单位 %。使用第三方不完整轨迹会报错。闭环的 score 为恢复 5 秒后误差小于 30 cm 且画面中心偏差小于 0.1 并存活的帧比例，success 还要求至少 90% 的时间达标且无退出，error_m 只统计存活帧。所有比例为 0–1。主结论以闭环结果为准。

## 2. 算法与标定边界

- raw 原始框。temporal 在对数宽高上进行带阻尼的因果趋势滤波，限制单帧异常创新。固定参数按 50 Hz 使用，丢失后重新初始化。轨迹切换要调用 reset。可能引入滞后。
- calibrated 以独立标注样本的检测框与参考框对数尺寸差中位数估计两个乘性增益，分别修正宽和高。combined 先标定再滤波。两者都不读取当前帧真值来估计增益。
- 默认每个模拟检测器生成独立的 256 对标定样本，含噪声和异常值。small/large 的标定和测试具有相同系统偏差，属于匹配标定验证。combined 和 unseen 的测试误差相同，但 unseen 使用正常检测器标定。shift 测试比标定缩得更小。框中心固定，尺寸只影响策略观测，不模拟视野裁切。固定乘性偏差与实际深度在单帧存在歧义，不能把匹配标定收益当成对未知偏差的泛化。
- 两种入口均可加 --calibration pairs.csv，单份文件覆盖所有模拟标定，表头 w,h,ref_w,ref_h。每行是同一目标匹配的检测框宽高和人工标注宽高，同一单位，至少 10 对正值。使用独立视频，排除裁切或遮挡标注不一致样本。该文件只替代增益估计，评估环境仍是合成误差。

|条件|尺寸误差|
|---|---|
|clean|原始理想框|
|small / large|恒定 −10% / +10%|
|jitter|对数宽高噪声标准差 0.05|
|outlier|标准差 0.03，5% 概率叠加对数跳变 ±0.30|
|combined / unseen|−10%，标准差 0.05，3% 跳变|
|shift|标定 −10%，测试 −15% 加抖动和异常|
|aspect|宽 −15%，高 +5%，加抖动和异常|
|drift|10 秒周期的对数尺寸漂移，幅值 0.1，加噪声|

## 3. 未知偏差的独立训练实验

```bash
INIT=runs/feedback71/best_L2.pt
python -u -m scripts.train_batch09 --init "$INIT" --device cuda --smoke --out runs/b09_smoke
python -u -m scripts.train_batch09 --init "$INIT" --device cuda --out runs/b09
```

使用同一初始模型。--init feedback 为固定反馈初始化，不等价于预训练。可追加 --plan、--resume 或用 --seeds 901 单独试跑。每个目录的代码和预算固定，不兼容时换目录。三组使用相同均匀混合 F0–F3 跟拍课程，均不加入定点复习。clean 保持理想框，frame 逐帧重抽系统偏差，episode 整个回合固定偏差。后两者同一边际分布，25% 概率系统偏差为零，其余均匀 ±8%，另叠加标准差 2% 的逐帧截断噪声，重置首帧无叠加噪声。F4/F5 不参与训练。

每组 901–903 三个训练种子，4×15 次更新、256 环境、每次 300 步，总共 41472000 次决策。只评估 Stage4。每个策略评估种子 149001–149003，每个场景 64 回合。各组并行配对评估，未启用滤波、标定或测试时更新。unseen 和 combined 在没有标定时完全等价，因此只运行 combined。另测 R11 基础任务保留。每个场景保存最后一组 episode 的第一条轨迹。真实框尺寸和带噪输入不同。

summary.csv 给出跨种子均值及相对 clean 训练的 score 增量（百分点）。cross_eval.csv 查看逐训练和评估种子结果。先看 small 与 large 的最差表现，再检查 clean、F5 及 R11 是否退化，比较 exit 和严格 success。按训练种子配对，不把所有仿真回合当作独立训练重复。若只有匹配标定有效，不能宣布解决了未知尺度偏差。
