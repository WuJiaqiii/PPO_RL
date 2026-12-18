# Batch11 单目低速跟拍 | C01–C08 训练与 T01–T08 评估

## 新版快速启动

在 experiment/filming-t01-t08 工作树根目录执行。使用 Python 3.10+、已安装 CUDA PyTorch 的环境和带 libx264 的 FFmpeg。安装后仍从仓库根目录运行，以便读取 configs。

```bash
git pull --ff-only
python -m pip install -e .
python -m unittest discover -s tests -v
DEVICE=cpu OUT=runs/check11 bash run_curriculum.sh --smoke
bash run_curriculum.sh
python -m follow.render runs/b11
LEVEL=C08 WEIGHT_DIR="$PWD/runs/b11" OUT=runs/b11_eval bash run.sh
```

短流程检查绕过晋级阈值，仅用于检查代码路径，正式评估会拒绝新版短流程权重。默认从内置反馈初始化起步，不需要外部权重。正式训练逐个运行 901、902、903。每个种子独立晋级。课程训练入口会自动检测已有 manifest 并续训，同一输出目录同时只启动一个进程。任一种子未达标时训练命令最终返回 2。三组均有 C08/passed.pt 后再启动默认三模型评估。

## 课程与实验配置

configs/base.yaml 定义学习率、并行数、采样步数、PPO 更新轮数和随机种子。extends 与课程引用相对声明文件解析，字典递归合并，列表整项替换。命令行参数优先。每次训练在 manifest.json 保存解析后的配置和源码指纹。调整配置或切换版本后请使用新目录。旧版模型可用 --init 加载，旧优化器存档不能跨版本直接 --resume。

|配置|训练内容|
|---|---|
|configs/training/curriculum.yaml|逐课晋级，同批并行环境中默认约 30% 重新采样已学课程|
|configs/training/sequential.yaml|逐课晋级，记录历史成绩，关闭历史采样与遗忘门槛|
|configs/training/mixed.yaml|Batch10 兼容基线，静止、直线、正弦和圆周混合，固定更新预算|
|configs/experiments/bbox_*.yaml|兼容基线的干净框、逐帧或整回合尺寸偏差对照|
|configs/evaluation/T01_T08.yaml|测试任务列表、种子、每种子回合数和时序滤波开关|
|configs/evaluation/visualization.yaml|视频类型、帧率、代表回合与渲染范围|

比较回放效果时用 sequential 作直接对照。mixed 的路线范围和预算不同。训练课程文件按顺序继承，修改前一关可能影响后续各关。机位间距 2 m、相机模型和 T01–T08 路线协议仍固定在代码中。

|课程|输入与任务|
|---|---|
|C01、C02|直接位置误差，小扰动悬停和扩大初始偏差的定点保持|
|C03、C04|切换单目框与自身状态，静止、直线|
|C05、C06|正弦与圆周、三维八字|
|C07|多种运动，横向风、每回合 ±10% 尺度偏差和逐帧抖动|
|C08|五种路线随机抽样，保留扰动，时间尺度 0.7–1.25 倍|

每个训练回合采样一条路线。连续拼接动作由独立测试 T06–T08 检验。默认每 5 次更新用固定验证样本复测，每课 64 回合、每回合 12 秒，去掉前 3 秒。完整飞完且至少 90% 计分时间满足该课距离误差和画面中心阈值才算成功。验证 RMSE 对退出后时刻按 2 m 计罚。晋级要求最少训练次数、连续三次通过成功率与 RMSE 门槛。C06 起容差放宽，课程分数不能替代 T 系列统一 30 cm 指标。

回放按当前策略重新采样，历史课等概率抽取。相对各历史关首次通过时的成功率，任一关下降超过 10 个百分点会阻止晋级并上调回放比例 10 个百分点，最高 50%。达到最大更新次数后停止该种子。每个 seed 目录有 status.json、train.csv、retention.csv、latest.pt。渲染训练目录生成 retention.png，展示每关最近一次验证。best.pt 按本课成功率优先、RMSE 次优选取，可能尚未达标。passed.pt 保存通过所有门槛时的策略。latest.pt 保存模型、优化器、训练位置和历史成绩。

## 分段运行

```bash
OUT=runs/one bash run_curriculum.sh --seeds 901 --through-level C06
OUT=runs/one bash run_curriculum.sh --seeds 901
# 若预算耗尽，按各课原上限另加 30 次，重复传入相同值不会累加
OUT=runs/one bash run_curriculum.sh --seeds 901 --extra-updates 30
# 从指定权重新建专项训练，重建优化器并复测历史基线
python -m follow.train --config configs/training/curriculum.yaml --device cuda --seeds 901 --start-level C07 --init runs/one/seed_901/C06/passed.pt --out runs/special
# 单模型评估
python -m follow.evaluate --config configs/evaluation/T01_T08.yaml --weights runs/one/seed_901/C08/passed.pt --device cuda --out runs/one_eval
python -m follow.render runs/one_eval --config configs/evaluation/visualization.yaml
```

## Batch10 兼容入口和测试协议

从 experiment/visual-rendezvous-ctbr 的 70734c6 整理。旧批次入口、配置、文档、测试留在原分支。请单独建工作树，旧 runs 目录无需搬动。以下命令从旧仓库根目录开始，按实际位置调整 WEIGHT_DIR。

```bash
export WEIGHT_DIR="$PWD/runs/b09"
git fetch origin
git worktree add -b experiment/filming-t01-t08 ../PPO_RL_T10 origin/experiment/filming-t01-t08
cd ../PPO_RL_T10
python -m pip install -e .
python -m unittest discover -s tests -v
ffmpeg -encoders | grep libx264
OUT=runs/b10_smoke VIDEO=none bash run.sh --smoke
bash run.sh
```

使用 Python 3.10+ 和已安装 CUDA PyTorch 的环境。视频需要含 libx264 的 FFmpeg。批处理读取 WEIGHT_DIR 下 clean_901、clean_902、clean_903 各自的 stage4.pt，按此顺序编号 model0–2。应使用与 Batch09 相同的网络和观测。每模型每任务 3 个评估种子，每种子 64 回合，总计 4608 回合。默认输出 runs/b10。中断后用相同参数加 --resume 复用已完成的评估，绘图会重新执行。改变配置请换 OUT。快速检查缩短了各段时间，不计作正式结果。

## 测试协议

冻结策略，1 ms 动力学步长，50 Hz 控制。输入由检测框与自身状态构成，输出 CTBR。采用仿真相机，目标沿世界 X 正方向相对期望机位偏移 2 米。弯道也使用固定世界坐标偏移，不保证机体始终位于目标运动方向后方。目标分段平滑启停，连续段间不重置。目标初始可见，未测试重新搜索。

|任务|时长（秒）|运动|
|---|---:|---|
|T01|30|静止|
|T02|60|直线|
|T03|60|正弦|
|T04|60|圆周|
|T05|60|三维八字|
|T06|90|静止、直线、正弦、圆周、八字、静止，分别 10/20/20/20/10/10 秒|
|T07|180|同上，分别 10/30/40/40/50/10 秒|
|T08|90|与 T06 同初态同路线，每 15 秒切换检测框扰动|

T02–05 首尾各静止 5 秒。T08 顺次为缩小、抖动、放大、组合误差、漂移、恢复干净框。按同模型、种子、slot 比较 T06 与 T08。六段绑定了不同动作，无法仅用 T08 分离各误差类型的因果效应。

score30 是去掉前 5 秒后机位误差小于 0.30 m 且归一化中心误差小于 0.1 的时间比例，退出后计失败。pass30 要求完整飞完且 score30 至少 90%，pass30_95 提高到 95%。同时报告 35/40 cm 档。complete 仅表示未提前退出。RMSE 和分位数统计有效轨迹，包含起步。阶段统计包含起步。

## 输出与回放

summary.csv 按权重和任务汇总，by_seed.csv 保留种子，manifest.json 记录参数和指纹。model0/160001/T08 下有 episodes.csv、phases.csv 和首条、按 score30 排序的中位、最差三条 NPZ。轨迹只保存到首次退出。x 每行是一个控制步结束时的数据，依次为机位误差、画面中心误差、距离、可见、退出、位置 XYZ、参考机位 XYZ、真实框和观测框各 cx cy w h、欧拉角（弧度）、本步四维动作。

默认每任务渲染首模型首种子的中位回合。每条含三维和俯视轨迹、误差、距离、姿态、框历史、控制量七张图，以及同步仪表盘、相机和外部视角视频。相机画面是几何投影重建，未运行检测网络或 AirSim。视频默认 25 fps，轨迹仍为 50 Hz。

```bash
python -m follow.render runs/b10 --trace worst --tasks T06 T08 --video dashboard
python -m follow.render runs/b10 --all-runs --trace median --video all --fps 10
python -m follow.render runs/b10/model1/160002 --trace first --video none
```

## 单模型与训练

```bash
python -m follow.evaluate --weights "$WEIGHT_DIR/clean_901/stage4.pt" --tasks T06 T08 --seeds 160001 --n 64 --device cuda --out runs/paired
python -m follow.render runs/paired
python -u -m follow.train --init runs/feedback71/best_L2.pt --device cuda --out runs/b10_train
WEIGHT_DIR="$PWD/runs/b10_train" OUT=runs/b10_new bash run.sh
```

评估可加 --temporal 或 --calibration pairs.csv，标定集至少十行，列为 w,h,ref_w,ref_h，须与测试集独立。训练使用独立短程任务，默认 clean 三种子、每种子 60 次更新。--arms clean frame episode 同时训练三组。省略 --init 使用内置反馈初始化，不能视为已训练的 feedback71。--resume 接续本版训练存档。旧实验请在原分支复现。
