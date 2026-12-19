# Batch14 | 更新强度、策略保护与初始化对照

以 Batch12 的 C07 为起点复查 Batch13 的负迁移。R、P 每组 30 轮 C08 固定预算微调，F 从初始化开始，按 C01–C08 固定课表训练。每组独立创建策略、Adam 和环境。源码、配置、权重或设备改变时换 OUT。本版修改过评估与消融代码，旧版实验的原始断点请在对应历史提交续跑。

## 启动顺序

默认使用 CUDA。R、P 需要 SOURCE/seed_901/C07/passed.pt 及 902、903 对应文件。SOURCE 默认 runs/b12，保留原目录。F 可独立运行。入口会进入仓库根目录，跨工作树时使用绝对路径。

```bash
git pull --ff-only
python -m pip install -e .
python -m unittest discover -s tests -p 'test_batch14.py' -v
# 极短检查，读取正式的 901 C07，结果不能用于正式评估
OUT=runs/b14_check bash run_batch14.sh train --check
# 一次启动全部 21 组，自动按 R、P、F 顺序运行三个种子
mkdir -p runs
nohup bash run_batch14.sh train > runs/b14.log 2>&1 &
tail -f runs/b14.log
```

也可以分批启动。同一 OUT 不要同时写入。训练中断重跑原命令，会从本组最近一次完整更新恢复并跳过已完成的训练。首次筛选建议先完成 R 组三个种子。

```bash
bash run_batch14.sh train --group R
bash run_batch14.sh train --group P
bash run_batch14.sh train --group F
bash run_batch14.sh compare
```

只跑部分实验可用 --arms R0 R1 R2 R7 --seeds 901。仅测试 P 又没有全部 R 结果时，显式指定 --group P --recipe R3。检查用不同 OUT，--check 只负责缩短流程，不能判断训练好坏。

## R | 单次采样后的梯度更新强度

[参数配置](configs/ablation/b14.yaml)。每轮 256×300 = 76800 个控制步，30 轮共 2304000 步。每轮固定约 30% 历史课采样，冻结组只验证。小批最后一个不足整批时仍更新，PPO 裁剪 0.2。数据用当前策略重新采集，初始条件和随机数种子按训练种子与轮次配对，动作分布变化后轨迹会分离。

|组|优化器目标|Epoch|每批样本|每轮梯度步|累计梯度步|
|---|---|---:|---:|---:|---:|
|R0|冻结 C07|0|—|0|0|
|R1|A2C|1|76800|1|30|
|R2|PPO|1|76800|1|30|
|R3|PPO|2|76800|2|60|
|R4|PPO|4|76800|4|120|
|R5|PPO|1|8192|10|300|
|R6|PPO|2|8192|20|600|
|R7|PPO|4|2048|152|4560|

R1/R2 同一批首次更新时重要性比例为 1，理论梯度一致，使用相同样本顺序。用 R2/R3/R4 检查全批重复更新，用 R2/R5、R3/R6、R4/R7 检查同 Epoch 的批大小效应。R7 为 Batch13 标准 PPO 对照。控制了环境样本量，计算量不同，不能只将结果归因于裁剪。

## P | 在同一 PPO 配置下比较保护机制

默认只用 R2–R7 最后一轮验证结果。依次比较满足历史下降限制的种子数、八课平均成功率、负均方误差。相同时选编号较小者。首次选择写至 selection.json 并锁定，记录所用种子；改变选择需换 OUT。独立测试不参与选择。

|组|处理|
|---|---|
|P0|选中的 PPO 配置重新独立运行，作为复现对照|
|P1|历史课动作蒸馏，固定系数 20，教师为 C07|
|P2|系数按最大历史成功率下降比例自适应，默认 20–80，验证后生效|
|P3|冻结 C07 的反馈线性层|
|P4|冻结 C07 策略均值和探索方差，仅学习零输出初始化的残差均值分支，Critic 仍更新|
|P5|固定蒸馏加回滚，连续两次验证未改善则恢复最佳模型和优化器并将 Actor 学习率减半|

最佳模型允许第 0 步，优先满足 C01–C07 相对初始成功率最大降幅不超过 10 个百分点，其次八课平均成功率和均方误差。P5 的 validation.csv 是回滚前数据；last.pt 是最后实际部署的策略。source_step 指示最终快照来自哪一步，rollbacks 指示回滚次数。

## F | 从初始策略检查学习收益

F0 内置反馈初始化、无训练；F1 反馈 + R7；F2 反馈 + A2C；F3 反馈 + R2；F4 反馈 + R7 和上关末策略蒸馏；F5 无手工反馈初始化 + R7；F6 无手工反馈初始化 + A2C。F5/F6 使用原网络随机 MLP、零线性层。F0–F4 使用对应种子的同一初始权重，不依赖外部 Feedback71 存档。F1–F6 每关依次训练 15、15、15、15、20、30、30、30 轮，合计 170 轮，不设晋级门槛。训练不足也按时切换，评估时检查退出率。F4 第一关没有历史样本，从第二关起以刚结束的上一关作为固定教师。F 组按全八课成功率和均方误差选模；检验课程训练收益以 last 为主。仅凭 R/P 不能推断从头学习效果。

## 独立评估与结果读取

```bash
# 默认外部评估全部 R 组、三个种子、last 权重
bash run_batch14.sh near
bash run_batch14.sh pilot
# 正式大场景，按需更改 ARMS
ARMS="R0 R1 R2 R7 P0 P1 P2 P3 P4 P5" bash run_batch14.sh wide
ARMS="F0 F1 F2 F3 F4 F5 F6" bash run_batch14.sh near
CHECKPOINT=best ARMS="R0 R1 R2 R7" bash run_batch14.sh pilot
bash run_batch14.sh compare
```

外部评估使用 SEEDS="901" 可只测一个训练种子，ARMS 只传已经完成的组名。near 为 T01–T08，pilot 为 144 回合小样本，wide 为正式 6×6 配对评估；支持 long、stress。只比较相同条件，先看 last，再看 best，避免把恢复第零步解释为模型提升。已有的轨迹渲染命令可直接使用。

- summary.csv 和 heldout.csv 汇总独立课程测试。验证种子 99100001，测试种子 99211203。按种子查看 C08、历史七课均值、历史最差、八课平均 RMSE。
- seed_*/组名/train.csv 记录实际累计样本和梯度步、更新后 KL、更新后超出裁剪区间比例、价值解释度、动作变化、奖励和训练失败次数。动作变化相对该组起点计算，F4 相对上关末策略。validation.csv 保留每关验证和回滚记录。冻结组没有 train.csv。
- compare 生成 paired.csv，包含课程及已完成的外部评估。delta_success_pp 为本组减对照的百分点，delta_rmse_m 为本组减对照的米数。R 组对照 R0/R1/R2/R7，P 组对照 P0/R0，F 组对照 F0/F1/F2/F5。按种子分开统计。优先检查 near 的 T08、wide 的 large 与 drift，再看汇总值。可只打包 CSV、JSON 和日志回传。

---
# Batch13 | C08 消融与算法对照

从相同训练种子的 Batch12 C07/passed.pt 出发。目标是判断 C07 之后继续更新是否有收益。所有组新建优化器，采用固定 30% 历史采样（C01–C07 等概率），关闭自动晋级。原 Batch12 的动态回放和优化器跨关状态不在此对照中。旧版训练、测试仍可使用，详见后文。

## 启动与续跑

在仓库根目录执行。默认从 runs/b12/seed_901/C07/passed.pt 等路径读取正式权重，按 901、902、903 顺序执行。只跑一个种子时加 --seeds 901。代码拒绝短流程检查权重。试运行和正式实验用不同目录。

```bash
git pull --ff-only
python -m pip install -e .
python -m unittest discover -s tests -p 'test_ablate.py' -v
# 低预算管线检查，默认只读 901
OUT=runs/b13_check bash run_ablation.sh train --config configs/ablation/pilot.yaml --group algorithm
# 正式全组，包含基线和三个方向的独立对照
mkdir -p runs
nohup bash run_ablation.sh train > runs/b13.log 2>&1 &
tail -f runs/b13.log
```

也可按组顺序执行以下命令。每组自动补 frozen、ppo，已完成的同配置实验复用结果。单次只启动一个写同目录的进程。再次执行原命令自动从每组最近一次更新续跑。更改训练参数、源权重或代码后换 OUT。SOURCE 指向含 seed_901 等子目录的根目录。

```bash
bash run_ablation.sh train --group algorithm
bash run_ablation.sh train --group stability
bash run_ablation.sh train --group history
bash run_ablation.sh train --group scale
bash run_ablation.sh compare
```

## 设计

|变量|相对 ppo 的单项改变|
|---|---|
|frozen|原始 C07，零更新，作为继续训练的收益基线|
|ppo|标准裁剪 PPO，4 轮、2048 小批、clip 0.2|
|a2c|同步 Advantage Actor-Critic，共用 GAE，单次全批梯度，无策略比值裁剪|
|low_lr|Actor 学习率降至三分之一|
|anchor|仅对历史课程样本约束动作与冻结 C07 一致|
|equilibrium|对零误差、静止、水平姿态时的归一化指令加零点惩罚|
|rollback|连续两次验证无综合改善，恢复最佳网络和优化器，Actor 学习率减半|
|lag|叠加 100 ms 前的三维视觉误差，增量线性分支零初始化|
|delta|叠加 100 ms 误差差分除以时间，截断至 ±5，分支与 lag 等参数量|
|ema|对深度误差做因果指数平滑，当前值权重 0.35|
|scale|只扩大 C08 训练检测框整回合偏差范围至 ±20%，保留原逐帧噪声|
|consistency|仅在 C08 训练上模拟框宽高再乘 0.9 和 1.1，约束两路动作接近原观测动作|

时序特征来自现有 13 维观测的前三维，按回合清空，首帧复制填充。大空间测试使用其已有输入限幅。没有额外目标真值进入 Actor。尺度一致性可能损害真实距离变化响应，需检查正常框性能。以上各组独立初始化，不串联。需要单独跑指定组时使用 --arms frozen ppo a2c 等。若需重现更长预算的退化趋势，另用 OUT=runs/b13_120 bash run_ablation.sh train --updates 120 --group stability。

## 指标与模型

默认每个非冻结组每种子 30 次更新、每次 256×300 个控制步，合计 2304000 个样本。PPO 和 A2C 的环境交互次数相同，梯度更新次数不同。A2C 复用学习率，首次对比仅作为起点。每 5 次及零更新时验证。历史课程相对本组第零步最大下降不得超过 10 个百分点，优先保留满足此项的模型，再按八课平均成功率、均方误差排序。best.pt 允许选择零更新。last.pt 为最终部署状态，回滚组记录回滚后模型。validation.csv 记录回滚前指标。state.pt 供原命令恢复。

- summary.csv 按种子、组、best/last 汇总独立测试种子 99211203 的结果，heldout.csv 保留各课程成绩。验证种子为 99100001。每课 64 个环境，前 3 秒不计分，再评 9 秒。
- 各组 train.csv 包括 reward、value_mse、explained_variance、更新后近似 KL、梯度步数及相对 C07 的动作变化。
- 各组 validation.csv 保留每关通过率、退出率、有效时刻有符号位置误差 dx/dy/dz（自身减参考，NED）、零状态四通道动作、回滚记录。
- compare 生成 paired.csv。差值均为实验组减基线。成功率单位为百分点，RMSE 单位为米。heldout 按课程配对，外部评估按评估种子、场景与回合编号配对。无有效 RMSE 的回合不计误差差值，使用 n_rmse 检查覆盖。按训练种子分别报告，禁止把重复评估视作独立训练种子。

## 外部验证

建议先比较 last，再比较 best，确认收益来自学习还是提前选模。按已完成组调整 ARMS 与 SEEDS。默认所有组及三个种子。脚本按模型逐个调用原评估器，可中断续跑。pilot 为每个模型 144 回合的大空间小样本，wide 为完整 6×6 配对实验。另支持 long、stress。

```bash
export ARMS="frozen ppo a2c"
export SEEDS="901 902 903"
bash run_ablation.sh near
bash run_ablation.sh pilot
CHECKPOINT=best bash run_ablation.sh pilot
bash run_ablation.sh compare
python -m follow.render runs/b13/bench/pilot/seed_901/ppo/last --tasks tour_clean tour_large
```

注意旧版 follow.train 不会恢复时序特征，Batch13 权重请通过本版评估入口使用。旧评估目录含源码指纹，跨版本重新评估请另选新目录。

---
# Batch12 大范围单目跟拍仿真

沿用 Batch11 的 13 维策略输入、4 维 CTBR、50 Hz 控制及 1 kHz 物理积分。新增 C09–C16 和独立配对评估。以下命令在 experiment/filming-t01-t08 的仓库根目录运行。旧版命令仍见本文下半部分。

## GPU 启动

```bash
git pull --ff-only
python -m pip install -e .
python -m unittest discover -s tests -v
DEVICE=cpu TRAIN_DIR=runs/b12_smoke bash run_large.sh train --smoke
mkdir -p runs
nohup bash run_large.sh train > runs/b12.log 2>&1 &
tail -f runs/b12.log
```

默认 TRAIN_DIR=runs/b12，从反馈初始化开始，依次运行三个种子 901–903。每次启动自动检查清单并接续。每个目录只能有一个写入进程。追加训练用同一条命令加 --extra-updates 30。--smoke 只检验管线，绕过晋级阈值。已有 Batch11 训练建议先保留原工作树，跨版本用 --init 导入权重，勿直接恢复旧优化器或复用旧目录。

```bash
# 可选，旧版 C08 单种子迁移。再次启动时保持 --init 和 --start-level 不变
TRAIN_DIR=runs/b12_901 bash run_large.sh train --seeds 901 --start-level C09 --init runs/b11/seed_901/C08/passed.pt
TRAIN_DIR=runs/b12_901 SEEDS=901 OUT=runs/b12_eval901 bash run_large.sh eval
```

## 课程和空间配置

[课程表](configs/training/large_scale.yaml) 引用 [边界与限制](configs/environment/large_3000m.yaml) 和 [相机](configs/camera/filming.yaml)。C01–08 沿用旧条件。C09 起采用 3000 × 3000 × 300 m 的无障碍 NED 空间，参考机位起始高度 20–150 m。机体与目标均受边界限制。速度上限 8 m/s，最小间距 2 m，最大机位误差 130 m。倾角保护沿用旧版。目标水平固定在参考机位沿世界 +X 方向的指定距离，弯道时不保证处于航向正后方。

|课程|初始光轴深度 m|跟拍间距 m|路线与参数|完整路线时长 s|
|---|---:|---:|---|---:|
|C09|5–10|5|静止|30|
|C10|10–20|8|静止|45|
|C11|5–30|10|静止或直线|60|
|C12|10–50|10|引入尺度、框中心及宽高噪声|90|
|C13|10–50|10|直线 1–1.5 m/s|180|
|C14|10–50|10|正弦或半径 45 m 的圆周|240|
|C15|10–50|10|三维八字、横向风扰动|360|
|C16|10–50|10|连续空间曲线，纵向覆盖 900–1500 m|600|

cruise 是曲线参数推进速度，实际三维速度随路线变化。深度与欧氏距离有侧向偏差。起点在地图西侧随机化。每回合目标初始可见，固定已知 0.30 m 方形目标，1920×1080、焦距 960 px。理想投影宽度不足 2 px 或离开画面时终止。大场景策略使用测量框及本机状态，按本机速度和起步时间限制误差输入，评分仍用真实完整误差。奖励考虑距离进展、位置误差、姿态、动作和退出惩罚。

训练使用 6 秒片段。大场景样本约 40% 从初始距离起步，约 60% 在路线随机时刻附近重新初始化。每五次更新验证一次，大场景从各关配置的初态开始，预留 8–35 秒稳定时间，再考核 12 秒。提前退出时按两倍该课容差计入后续 RMSE。C09–16 课程容差 0.75–7 m，主要用于晋级。完整任务表现通过下面独立测试判断。不得把训练片段、晋级成绩当成完整长航程结果。

## 独立评估与可视化

```bash
# 三种子通过 C16 后
bash run_large.sh eval
bash run_large.sh long
bash run_large.sh stress
python -m follow.render runs/b12
python -m follow.render runs/b12_eval --tasks tour_clean tour_combined --fps 10
python -m follow.render runs/b12_long --trace worst --video dashboard --fps 10
# 用新权重复测原 T01–T08
LEVEL=C16 WEIGHT_DIR="$PWD/runs/b12" OUT=runs/b12_retention bash run.sh
# 旧版单模型在新环境的 144 回合预检
python -m follow.survey --config configs/evaluation/pilot.yaml --device cuda --weights runs/b09/clean_901/stage4.pt --out runs/b12_pilot
```

|命令|配置|组合和时长|三模型回合数|
|---|---|---|---:|
|eval|large_scale.yaml|6 路线 × 6 视觉条件，180 s|5184|
|long|long.yaml|tour × 6 视觉条件，600 s|864|
|stress|stress.yaml|直线及 tour × 6 条件，50–100 m、3–5 m/s，180 s|1728|

测试使用独立种子 260001–260003，每组 16 条。静止、直线、正弦、圆周、三维八字、连续空间曲线分别配正常、缩小 10%、放大 10%、像素抖动、周期 30 s 的 ±10% 尺度漂移、缩小加像素抖动。抖动对中心和宽高分别加入标准差 2 px 和 1 px 的截断正态噪声。所有组都保留同源风扰动。按 model、seed、route、slot 配对比较。评估按模型和种子断点接续，改配置请换 OUT。

summary.csv 按模型、路线和扰动汇总。episodes.csv 保留逐回合数据。complete 表示完整飞完。success 要求全程未退出，且去除前 40 秒（stress 为 80 秒）后，至少 90% 的时间机位误差小于 3 m、画面中心偏差小于 0.1。score 是对应占比，score_1m 是更严格的占比。退出后计失败。rmse_m 和 range_mae_m 仅统计计分窗口内的有效轨迹，n_scored 为有对应有效样本的回合数。first_good_s 为首次进入容差区的时间，未进入时留空。longest_s 为全回合最长连续达标时间。默认保存首条、中位和最差样本。视频为归一化框的合成示意，非实景。新增相对误差和像素宽度曲线。可用 --video none 仅绘图。

---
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
