# Course 19 下一批仿真实验

种子 71 的共享 DAgger 在 27.5–30 m/s 两关合计成功 106/128，低扰动 PPO 后降至 57/128。时序对齐 PD 在两条随机长航线达到 60/128，普通轨迹 PD 为 7/128。此轮分别检查 PPO 切换、时序对齐和启动配平。

| 阶段 | 对照 | 筛查评估 |
| --- | --- | --- |
| `handoff` | 冻结共享 DAgger、继承 Actor Adam、重置 Actor Adam、重置并将 Actor 学习率降到 `1e-5`。Critic 状态、PPO 设置、课程顺序和采样种子保持一致 | 12.5–20 m/s 旧关、27.5–30 m/s，以及 20 m/s 单延迟和联合扰动。保存首个 PPO 分段更新后、首轮后和末轮权重。记录分段近似 KL、裁剪比例、实际更新数和提前停止 |
| `alignment` | 普通/时间对齐 PD 教师 × 原始/时间对齐学生观测，共四组。相同轨迹同时生成两套标签和两套观测，四组从相同权重、用相同采样预算做一次 DAgger 数据汇集后的监督拟合 | 20 m/s 无延迟、单延迟和联合扰动、曲线联合扰动、两条留出的随机长航线。冻结 DAgger 和两种 PD 同场对照 |
| `trim` | 原始启动与配平启动，复评源模型、共享 DAgger、轨迹 PD，并读取同批已完成的 PPO 候选 | 27.5 和 30 m/s。比较第 3–6 秒超差时长、末 5 秒沿程误差和配对成败 |

学生时序对齐用延迟位置加观测速度乘实际观测年龄，修正当前两组位置相关特征。历史误差通道、观测维数、课程评分、物理约束和部署的 PD 比较角色均沿用原实验。长航线报告保留评分容差内的时长比例，并补充后半程和末段误差。所有方法在同一条件下核验初始场景哈希，配平比较同时核验配平前的场景哈希。

## 服务器启动

补丁基于 `8609b4f`。使用上批相同的环境。源目录需要 `launch.json`、`last_accepted.pt`，上一批目录需要 `manifest.json`、所选种子的 `dagger.pt` 和用于核验的冻结评估单元。

```bash
common=(--source-run runs/course19_65/seed_71
        --prior runs/course19_generalization --training-seed 71 --device cuda)

CUDA_VISIBLE_DEVICES=0 bash run.sh followup "${common[@]}" \
  --out runs/course19_followup_smoke --smoke

CUDA_VISIBLE_DEVICES=0 nohup bash run.sh followup "${common[@]}" \
  --out runs/course19_followup_71 \
  >/dev/null 2>&1 &
```

默认依次执行三个阶段。`--stage handoff`、`--stage alignment` 或 `--stage trim` 可单独运行阶段，使用相同参数和输出目录可复用完成的权重和逐场景评估。尚未写出权重的训练臂会重新运行。若希望配平扫描包括 PPO 候选，先完成 `handoff`。各阶段的完成标志是其目录中的 `comparison.json`。冒烟只测短流程，正式筛查使用原始时长。

## 查看进度与评估报告

日志在每次正式运行的输出目录中追加写入。后台启动时可丢弃外层输出，训练和诊断的输出仍由运行程序写入对应目录的 `run.log`。

```bash
out=runs/course19_followup_71
bash run.sh followup-status "$out"
bash run.sh followup-status "$out" --watch
tail -f "$out/run.log"
```

| 文件 | 如何使用 |
| --- | --- |
| `run.log` | 完整日志和失败追踪，续跑会追加时间标记 |
| `progress.json` | 当前阶段、训练轮或评估课程、种子、方法，以及已完成、剩余和复用单元 |
| `report.html` | 可直接在浏览器打开或复制到本地的评估页面。运行中定期刷新，展示已评估课程的成功率、样本数、尾部 P95 和可用的配对成败 |
| 各阶段的 `comparison.json` | 完整汇总。适用于后续分析、复查和独立评估 |

总进度按工作单元计算。一次训练块、一次标签采集或拟合和一个评估单元各记一项，实际耗时因阶段而异。一个评估单元对应一种方法、一个课程和一个场景种子。部分评估的成功率按已完成回合计算，页面同时列出种子覆盖。使用此前版本的实验目录续跑时，已完成的权重和评估能复用，计数会在读取缓存后更新。

默认每个 PPO 训练臂跑一轮，每个训练块 32 个环境。筛查每关 2 个新场景种子、每种子 16 回合。将 `--training-seed` 换为 171 或 271 并更换输出目录，可从对应的上批 DAgger 权重复跑。此分流种子与评估场景种子分开记录。

## 冻结确认

筛查完成后，在另一批新场景上复评**同一批权重**，每关 4 个新种子，每种子 32 回合。

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh followup "${common[@]}" \
  --preset confirmation --frozen-from runs/course19_followup_71 \
  --out runs/course19_followup_71_confirmation
```

判读顺序是高速与延迟的配对成功、中速保持、留出长航线尾部误差和约束事件。若高速表现从首个 PPO 分段就下降，优先比较继承与重置 Actor Adam 的差异。若只有对齐教师组改善，说明标签值得优先调整；若只改学生观测也改善，说明输入时序本身有贡献。若高速候选只在配平后改善，应同时列出原始启动条件的成绩。筛查与确认记录分别保留。
