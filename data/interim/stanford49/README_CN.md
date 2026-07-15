# 49 Ah LFP 软包电芯数据：可直接使用版本

## 数据定位

这套数据对应 LG Chem 49 Ah LiFePO4/graphite 软包电芯，不是 SNL 18650 循环老化数据。

最适合的任务：

1. 真实车辆工况下的 SOC 估计；
2. 恒流容量标定与低倍率电压特性分析；
3. GITT 脉冲电阻、OCV 松弛特性和等效电路参数辨识；
4. 物理模型、机器学习模型和混合模型的单电芯验证。

不适合作为 SOH/RUL 主数据集，因为只有单电芯、缺少长期循环老化轨迹、循环寿命标签和多电芯统计。

## 已完成的处理

- 由四条恒流充放电记录估计参考容量：**49.8560 Ah**；
- 明确电流符号：正值为放电，负值为充电；
- 对真实工况删除重复时间戳，并降采样为 1 Hz；
- 真实工况 SOC 由初始 SOC 和库仑积分得到；
- 恒流数据同时保留 49 Ah 标称 SOC、参考容量 SOC 和按单次实验归一化 SOC；
- GITT 原始数据不盲目统一采样率，而是提取脉冲级汇总表；
- 固定划分为 profile 1–5 训练、profile 6 验证、profile 7 测试；更推荐 7 折 leave-one-profile-out。

## 文件说明

| 文件 | 用途 |
|---|---|
| `real_world_1hz.csv.gz` | SOC 模型的直接训练数据 |
| `constant_current_1hz.csv.gz` | 容量标定、低倍率电压曲线、SOC 标签核验 |
| `gitt_pulse_summary.csv` | 全部 GITT 脉冲及边界脉冲 |
| `gitt_main_pulses.csv` | 主要 GITT 脉冲，适合画 R0–SOC 曲线 |
| `dataset_manifest.csv` | 原始文件规模、采样周期、范围和推荐用途 |
| `real_world_quality.csv` | 每条真实工况的数据质量与 SOC 终值 |
| `dataset_config.json` | 电芯参数、符号约定和划分配置 |
| `quick_start.py` | 最小读取与滑动窗口示例 |
| `prepare_stanford49.py` | 从原始 ZIP 重新生成本目录 |

## SOC 任务建议

建议输入为过去 60–300 秒的 `voltage_v`、`current_a`，预测窗口末端的 `soc_target`。不要把同一 profile 的相邻窗口随机拆到训练集和测试集，否则会产生明显数据泄漏。

优先评估：MAE、RMSE、最大绝对误差，并分别报告高 SOC、中 SOC、低 SOC 区间误差。LFP 平台区电压对 SOC 不敏感，因此仅用瞬时电压回归通常效果不可靠，应使用时间窗口、库仑积分特征或 ECM/EKF 混合结构。

## 标签说明

- `soc_nominal_49ah`：按 49 Ah 标称容量积分，部分工况末端会略低于 0；
- `soc_calibrated_qref`：按恒流实验估计的 49.8560 Ah 积分；
- `soc_target`：将校准 SOC 限制在 0–1，作为工程训练标签；
- 真实工况没有独立 SOC 传感器标签，因此其 SOC 本质上仍是库仑积分参考值，不应表述为完全独立的真值。

## GITT 注意事项

`gitt_0_17C.mat` 为约 0.1 s 采样，其他倍率混合使用 1 s 与 60 s 采样。不能直接把四个文件按行拼接训练。`apparent_r0_ohm` 使用电流阶跃前后首个采样点估计，包含首采样延迟内的动态影响，适合做同一采样制度下的相对比较，而不是无条件当成严格瞬时欧姆内阻。
