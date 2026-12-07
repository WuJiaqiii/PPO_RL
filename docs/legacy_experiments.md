# 历史实验与旧存档

## Course 19 旧存档

课程配置及代码的 SHA-256 校验用于保护旧实验的续训与配对评估。本次清理重排了代码文件，新运行的源身份随之更新。使用创建存档时的 Git 版本、原环境和原参数读写既有训练目录。包含 2026-12-07 宽面板诊断入口的旧版为 [`217a60dc7b8a531ddc3f0217878b45a939ecd635`](https://github.com/WuJiaqiii/PPO_RL/commit/217a60dc7b8a531ddc3f0217878b45a939ecd635)。

从当前仓库创建独立目录，原工作区仍可用于新的实验。若更早的存档未通过身份校验，查找生成它的确切提交，并以该提交创建工作树。

```bash
git fetch origin
git worktree add --detach ../PPO_RL-course19-legacy 217a60dc7b8a531ddc3f0217878b45a939ecd635
cd ../PPO_RL-course19-legacy
```

以下示例使用服务器原有的 PyTorch CUDA 环境。用实际绝对路径替换两个变量。对于只完成部分场景的面板，指向此前的 **同一个** 面板目录，使用相同设备类型、PyTorch 版本、种子和筛选参数。已完成的数据单元会通过身份检查后复用。

```bash
source_run=/path/to/runs/course19_65/seed_71
panel=/path/to/runs/course19_wide_20261207/panel
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_course19_diagnostics.py panel \
  --device cuda --run-dir "$source_run" --out "$panel"
```

如果在旧版从头做诊断，可用独立输出路径先运行 `trim --smoke`。只续训旧模型时使用该版本的 [Course 19 训练说明](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/docs/task_conditioned_curriculum.md#6-远程-gpu-运行)和原实验的 `--resume` 参数。续训恢复路径同时涉及检查点、优化器、回放与随机数状态。

## 归档的消融实验

旧命令、对应配置和源码可以在同一个 [固定提交的完整 README](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md) 中取回。在匹配的工作树运行，使用原训练归档中的模型与报告，另选输出目录。Git 中的源码和配置只包含实验定义，权重、逐回合结果及其他运行产物由现有服务器归档提供。

| 实验 | 固定版本命令 | 配置目录 `configs/cooperative_ablations/` |
| --- | --- | --- |
| 第 30 档旧关回放、动作上下文、PD 残差 | [消融与续训](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md#L146-L188) | `01_*`–`03_*` |
| 第 35 档保持训练、旧关教师复验 | [保持与教师复验](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md#L190-L244) | `04_*`–`05_*` |
| 跨速度迁移与并行验证 | [跨速度与补充实验](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md#L246-L337) | `06_*`–`07_*` |
| 时变延迟、时间戳及对时可靠性 | [延迟与对时](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md#L339-L403) | `08_*`–`10_*` |
| 跟踪复跑、52 关残差泛化、30 m/s 仿真限幅 | [复跑、泛化与限幅](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md#L405-L459) | `11_*`–`13_*` |

## 保留的入口

- 早期 29 档课程的唯一副本位于[协作飞行实验记录](cooperative-flight/README.md)。该目录中的 `source_snapshot.zip` 同时提供当前运行器所需的仿真源文件。用于 V2 的运行器与补丁随仓库发布。
- V2 的 52 与 59 档运行、续训和回放入口仍位于 `scripts/`，可参考旧版[训练、冻结评估及续训命令](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md#L69-L145)和 [40° 课程、59 关与回放命令](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md#L461-L525)。
- PN 独立对比入口是 `scripts/run_cooperative_pn_comparison.py`，配套配置仍在 `configs/cooperative_ablations/18_*.json`。
- Rescue、九阶段顺序课程与精度课程仍可使用原命令和配置。[Rescue 与精度课程命令](https://github.com/WuJiaqiii/PPO_RL/blob/217a60dc7b8a531ddc3f0217878b45a939ecd635/README.md#L14-L67)
