# Batch32：伺服云台前馈与快响应伺服

版本：32.0.0  
分支：`experiment/b30-fixedwing-guidance-ablations`（继续使用统一分支，不新建分支）

## 1. B31 复盘

B31 的最佳解析组合是 gimbal（理想目标跟踪）+ 3D APN：**69/75（92.0%）**。  
真实伺服云台 `gimbal_servo` + 3D APN 为 **59/75（78.7%）**，差距来自：

- 云台角速率/角加速度限制；
- 云台控制器只依赖比例跟踪，存在相位滞后；
- 目标在接近 1 m 时角速度很高，FOV 很快丢目标；
- 理想 gimbal 剩余 6 个失败，最小距离约 1.1–1.8 m，仍是近距 FOV/终端问题。

B31 的 `e2_gimbal_apn` 剩余 6 个失败：`turns` 4/15、`mixed` 2/15；  
伺服云台 baseline 的 16 个失败：`turns` 8/15、`mixed` 4/15、`surge` 3/15、`climb` 1/15。

## 2. 本版代码修改

### 2.1 云台目标角速度前馈

在 `gimbal_servo` 的两轴跟踪中增加目标方位/俯仰角速度前馈：

```yaml
world:
  camera:
    mode: gimbal_servo
    gimbal_servo_feedforward: 1.0
```

- 比例项继续消除画面误差；
- 前馈项补偿目标相对机体的 LOS 角速度；
- 角速率/加速度限位仍然生效；
- 目标丢失时不更新前馈；
- 训练 reset 时清零前馈状态和上一目标角。

### 2.2 更快的云台伺服配置

新增消融 variant：

```yaml
gimbal_servo_rate_deg_s: 180
gimbal_servo_accel_deg_s2: 900
gimbal_servo_gain: 12
```

用于回答“若真实云台角速率更快，能恢复多少理想 gimbal 的收益”。这不是实机硬件的保证，需要按实际云台参数再标定。

### 2.3 本版还实现但暂未采用的探索

- `approach_speed_control`：接近段限制 closing；
- `fov_assist_gain`：目标接近云台限位时让飞机主动转向；
- `terminal_speed_control`：终端速度规划。

在 1 个测试种子的快速筛选里，这些项对当前 6 个近距失败没有明显改善（或等价），因此保留为默认关闭的消融开关，不作为本版推荐配置。

### 2.4 新增关键 variants

- `e2_servo_apn_ff05`
- `e2_servo_apn_ff`
- `e2_servo_apn_ff15`
- `e2_servo_fast_ff`
- `e3_ppo_servo_fast_apn`

## 3. 5 个测试种子结果

测试配置：5 个测试种子（429101–429105），75 回合/组合，目标 100 m/s，追踪 cap 125 m/s，1 m 球，0.25 px 抖动。

| 组合 | 捕获 | 捕获率 | 95% CI |
|---|---:|---:|---|
| gimbal + APN 3D（理想） | 69/75 | 92.0% | 83.6–96.3% |
| gimbal_servo + APN 3D（B31 基线） | 59/75 | 78.7% | 68.1–86.4% |
| gimbal_servo + feedforward | **63/75** | **84.0%** | 74.1–90.6% |
| gimbal_servo fast + feedforward | **65/75** | **86.7%** | 77.2–92.6% |

配对：

- baseline → feedforward：**+4 / -0**，59 个共同成功，时间差中位数 0；
- feedforward → fast：**+2 / -0**，63 个共同成功，时间差中位数 0；
- fast → 理想 gimbal：理想模型仍多 **+6 / -2**，共同 63 个，时间差中位数 0；
- 即：伺服云台改善到理想 gimbal 的 **96.2%**（65/69）捕获数，但仍差 4 个回合。

### 分目标族

| 组合 | retain | surge | turns | climb | mixed |
|---|---:|---:|---:|---:|---:|
| gimbal_servo baseline | 15/15 | 12/15 | 7/15 | 14/15 | 11/15 |
| servo + feedforward | 15/15 | 13/15 | 8/15 | 14/15 | 13/15 |
| servo fast + feedforward | 15/15 | 14/15 | 9/15 | 14/15 | 13/15 |
| ideal gimbal | 15/15 | 15/15 | 11/15 | 15/15 | 13/15 |

- `mixed` 从 11/15 提升到 13/15，已经与理想 gimbal 持平；
- `turns` 从 7/15 提升到 9/15，剩余与理想差 2 个；
- `surge` 剩 1 个差距；`climb` 剩 1 个差距；
- 所有失败仍是 `visibility`；0 次超速/倾角越界；峰值倾角约 59.2°，速度约 124.6 m/s。

### E3 PPO

B31 的 `e3_ppo_apn` 在训练种子 3001 的 8 次更新后，fixed/best/last 均为 69/75；本次未把 PPO 作为主线。B32 新增 `e3_ppo_servo_fast_apn`，用于下一轮在最优伺服云台基线上训练。

## 4. 结论

1. **云台跟踪滞后是真实伺服云台与理想云台差距的主要来源之一**；前馈带来 +4/75，快响应伺服再带来 +2/75。
2. **最快代理组合达到 86.7%**，已经接近理想 gimbal 92.0%；剩余 4 个回合差距主要是 `turns`。
3. **真正剩余的理想 gimbal 失败是近距 FOV/捕获窗口问题**：最小距离 1.1–1.8 m，大约只剩 0.1–0.8 m 的差距。
4. **approach speed、FOV assist、terminal speed control 目前没有稳定增益**，不应作为主配置；keep optional for further ablations.
5. **PPO 还没有在快伺服新基线上训练**；下一轮应使用 `e3_ppo_servo_fast_apn`。

## 5. 下一批实验命令

```bash
cd /media/kaneki/5490675f-8f6a-4932-bae3-f457edde3ca0/wujiaqi/UAV_RF/code-dsh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate airsim
git pull --ff-only

SEEDS="429101 429102 429103 429104 429105"
OUT="runs/b32"

# 5-seed 关键复验
for v in e2_servo_apn e2_servo_apn_ff e2_servo_fast_ff e2_gimbal_apn; do
  python -u batch30.py full --variant "$v" --out "$OUT" --seeds $SEEDS
done

# 1-seed 快速筛选
python -u batch30.py full --variant e2_servo_fast_ff --out "$OUT" --seed 429101
```

快伺服 PPO 基线：

```bash
for seed in 3001 3002 3003; do
  python -u batch30.py all \
    --variant e3_ppo_servo_fast_apn \
    --train-seed "$seed" \
    --out "runs/b32_e3_s${seed}" \
    --seeds $SEEDS
done
```

当前运行结果：

- `runs/b31_clean/e2_servo_apn/full/`：B31 baseline 59/75；
- `runs/b32_ablation/e2_servo_apn_ff/full/`：63/75；
- `runs/b32_ablation/e2_servo_fast_ff/full/`：65/75；
- `runs/b31_clean/e2_gimbal_apn/full/`：69/75；
- `runs/b31_e3_s3001/e3_ppo_apn/all/`：B31 PPO 69/75，无增量。

## 6. 下一步重点

1. 在 `e3_ppo_servo_fast_apn` 上做多训练种子/更长 PPO；
2. 给云台加入检测延迟、丢帧、遮挡和真实伺服标定；
3. 修终端切换或去掉 `apn_terminal`：当前纯 APN 更好；
4. 继续针对 `turns`（当前 9/15）和剩余近距 FOV 失败做终端/捕获角研究；
5. 当前理想 gimbal 92%、快伺服 86.7%，已是较强基线；不应再用 PPO 代替几何/终端修复。
