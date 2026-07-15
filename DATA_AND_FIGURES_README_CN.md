# 完整数据与图片说明

## 本包已经包含

### Stanford 49Ah 原始数据

```text
datasets_put_here/stanford49/stanford49_49Ah_raw.zip
```

### Stanford 中间数据

```text
data/interim/stanford49/
```

包括：

- `real_world_1hz.csv.gz`
- `constant_current_1hz.csv.gz`
- `gitt_main_pulses.csv`
- `gitt_pulse_summary.csv`
- 容量参考、质量检查和数据清单

### Stanford 统一处理后数据

```text
data/processed/stanford49/
```

包括：

- `timeseries.csv.gz`
- `pulses.csv.gz`
- `metadata.json`
- `issues.json`
- `preprocessing_report.json`

### 已生成图片

```text
figures/figure_pack_week2/
```

当前包含 Stanford real-driving、恒流、GITT、SOC 预测和 baseline 对比图片。

## 图片代码

完整绘图入口：

```bash
python generate_all_figures.py
```

分模块运行：

```bash
python scripts/figures/plot_stanford49.py
python scripts/figures/plot_snl.py
python scripts/figures/plot_baselines.py
```

Windows 可以直接双击：

```text
RUN_FIGURES_ONLY.bat
```

## SNL 数据位置

SNL 原始数据尚未包含在本包中。将 SNL ZIP、CSV 或解压文件夹放到：

```text
datasets_put_here/snl/
```

随后运行：

```text
RUN_ALL.bat
RUN_FIGURES_ONLY.bat
```

有真实 SNL 处理后数据时，绘图代码会自动生成容量退化、SOH、EOL 和温度相关图。
