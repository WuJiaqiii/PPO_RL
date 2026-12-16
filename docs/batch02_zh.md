# 第二批实验 · 定点抗扰与离线视频构图

先评估现有权重，确认需要重新训练的场景。A 和 B 独立，B 没有飞控接口。B 使用理想二维检测框序列，不包含三维投影、检测网络或真实视频解码。两组均不更新权重。

## 启动

在仓库根目录执行。依赖项目的 PyTorch 环境和 NumPy，绘图建议 matplotlib 3.8+。B 可仅安装 NumPy。默认权重为 runs/scratch71/best_L2.pt 和 runs/feedback71/best_L2.pt。若压缩包直接解压在项目根目录，在涉及 A 的命令末尾追加 `--models scratch71/best_L2.pt feedback71/best_L2.pt`。只加载可信权重。

```bash
python -m scripts.run_batch02 --plan --out runs/b02
python -m unittest discover -s tests -p test_batch02.py -v
python -m scripts.run_batch02 --smoke --out runs/b02_smoke
python -u -m scripts.run_batch02 --out runs/b02 --device cpu
python -m scripts.plot_batch02 runs/b02
```

仅运行其中一组可用以下命令。CUDA 需本机支持，CPU 和 CUDA 的同名种子未必产生相同样本。

```bash
python -u -m scripts.run_batch02 --suite A --device cuda --out runs/a02
python -u -m scripts.run_batch02 --suite B --out runs/b02_crop
```

中断后原命令加 `--resume`，按场景和评估种子跳过已完成项，核对设备、权重哈希和配置。新任务使用新目录。短测试每项只有 12 帧，不能验证阵风和长时保持。ETA 按已完成任务均时估计，A7 耗时较长。默认每项 128 条，评估种子 81001、81002、81003，可用 `--n 64 --seeds 81001 81002` 修改。训练种子仍只有 71。

## A · 单机定点

每个种子各策略共享初态、扰动和观测噪声，保持 50 Hz 决策、1 kHz 积分，沿用原 L2。除 A7 外每回合 6 秒。下表参数为仿真实验假设。

|编号|相对 L2 的改动|
|---|---|
|A0|无|
|A1|各轴初始位置偏差均匀分布 ±0.95 m|
|A2|各轴初始旋转向量 ±0.22 rad，速度 ±0.45 m/s|
|A3|恒定随机水平方向加速度 0.2 m/s²|
|A4|第 2 至 2.5 秒施加水平加速度 0.75 m/s²|
|A5|阻力参数 0.06–0.14，两个响应时间常数分别 0.06–0.18 秒|
|A6|全观测延迟两帧，位置和速度各轴均匀噪声 ±0.015 m 或 m/s|
|A7|无额外扰动，延长至 60 秒|
|A8|叠加 A1–A6，持续与短时扰动同向|

扰动为决策步开始时的等效速度增量，未建模真实气流。越界沿用原 Hold 判据，首次越界后冻结计分。稳定要求没有越界且最后 1 秒每帧位置误差与速度模长均小于 0.1（SI），姿态代理量模长小于 0.087。A7 仅考查末秒稳定和全程越界，不能表示全程都在 10 cm 内。全时域 RMSE 受时长影响，跨时长优先比较末端误差。建议先看各项是否达到 95% 稳定且零越界，未通过时检查单因素与组合差异。

## B · 离线数字裁剪

25 fps 合成全画幅，中心与宽高均归一化。裁剪窗口宽高各为原画幅的 46%。每段 6 秒，B8 为 60 秒。B0 居中静止，B1 偏置静止，B2 匀速，B3 变速，B4 曲线，B5 增加尺寸变化，B6 增加宽高比变化，B7 增加整体缩放，B8 长时曲线与尺寸变化。B7 仅模拟画面尺度，不能替代相机标定测试。

fixed 固定居中，direct 逐帧依框裁剪，offline 利用整段视频最小化中心偏差平方和与相邻裁剪中心差分平方和（权重 16），随后限制到画幅边界。offline 使用未来帧，不能用于证明实时性能。visible 为框全部位于裁剪窗内的帧占比，whole_clip 为整段无裁断的片段比例。center_rms、p95_center 按裁剪窗尺寸归一化，jitter 为裁剪中心二阶差分模长均值。先筛选可见率 ≥98% 的方法，再比较中心偏差和抖动。全可见时仍需报告两者。

## 输出

A/B_by_seed.csv 和 A/B_summary.csv 分别提供各个种子结果及跨种子均值、样本标准差。单种子标准差留空。p95_final_m_mean 是各批次 P95 的平均。每项 JSON 保存全批指标，同名 CSV 仅记录首样本。A 为每次决策后的 NED 位置误差，B 为原始框及三种裁剪中心。绘图输出 A.png、B.png 和 B8_example.png。示例结果见 [A 汇总](batch02_A.csv) 和 [B 汇总](batch02_B.csv)。
