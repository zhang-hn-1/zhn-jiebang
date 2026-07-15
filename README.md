# 电池数据统一工程包：Stanford 49Ah 与 SNL

## 1. 当前状态

本工程包已经对上传的 Sandia 压缩包完成一次真实的 LFP 全量预处理，结果已经直接放入工程中。

已完成结果：

- 原始清单文件：374 个
- LFP 子集：95 个
- 成功处理：95 个
- 失败：0 个
- 统一格式记录：435,467 行
- 时序文件：62 个，433,334 行
- EIS 文件：33 个，2,133 行
- 循环级汇总：1,614 行
- 质量检查通过：95 个

当前 SNL 数据用于 SOC 预处理、跨温度与跨倍率泛化、Abuse 异常工况验证和 EIS 辅助分析。该数据没有完整寿命衰减轨迹，因此 `soh` 保持为空，不直接构造 RUL 标签。

Stanford 49Ah 原始数据尚未提供，所以 Stanford 清单和读取器目前是待验证模板，没有虚构 EV driving、GITT、SOC 或 SOH 字段。

## 2. 解压后可直接查看的结果

### Excel

- `results/snl_lfp_run_report.xlsx`
  - 运行总览
  - 文件级汇总
  - 循环级汇总
  - EIS 汇总
  - 质量检查
  - 处理索引

- `data/processed/snl/snl_lfp_processed_samples.xlsx`
  - Reg 时序样例
  - Mod 时序样例
  - Abuse 样例
  - EIS 样例
  - 文件、循环和质量汇总

- `data_status_table.xlsx`
  - Stanford 与 SNL 数据状态
  - 统一 schema
  - 质量门槛
  - 交付物状态

### CSV

完整统一格式数据位于：

```text
data/processed/snl/
```

主要汇总文件：

```text
data/processed/snl/processed_index.csv
data/processed/snl/cycle_summary.csv
results/snl_lfp_file_summary.csv
results/snl_lfp_cycle_summary.csv
results/snl_lfp_eis_summary.csv
results/snl_lfp_quality_checks.csv
results_registry.csv
```

### 图片

```text
figure_pack_week2/
figure_pack_week2/run_outputs/
figure_pack_week2/registered_runs/
```

其中包括：

- 数据文件数量与数据行数统计
- 容量与温度关系
- Reg 与 Mod 电压曲线
- Abuse 电流和温度曲线
- Pristine 与 Cycling EIS Nyquist 图
- 质量检查统计

## 3. 环境安装

建议使用 Python 3.10 或 3.11。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. 一键重新运行全部 SNL LFP 数据

PowerShell：

```powershell
.\run_snl_full.ps1 -RawInput "D:\你的路径\数据集.zip" -Workers 4
```

CMD：

```bat
run_snl_full.bat "D:\你的路径\数据集.zip" 4
```

Python：

```powershell
python run_snl_full.py --raw-input "D:\你的路径\数据集.zip" --workers 4
```

该命令依次执行：

1. 递归解压外层和内层 ZIP
2. 只筛选 LFP 数据
3. 并行转换为统一 schema
4. 生成文件级、循环级和 EIS 汇总
5. 运行质量检查
6. 生成 Excel 报告
7. 生成所有图表
8. 更新结果登记图
9. 默认删除临时解压缓存

需要保留解压缓存时：

```powershell
python run_snl_full.py --raw-input "D:\你的路径\数据集.zip" --workers 4 --keep-extracted
```

## 5. 读取单个 SNL 文件

```powershell
python scripts\readers\read_snl_sample.py `
  "D:\你的路径\LFP_4_25C_Reg.xlsx" `
  --output data\interim\snl_lfp_sample_unified.csv `
  --head 5000
```

## 6. 单独重新生成报告

```powershell
python scripts\build_snl_reports.py --project-root .
python scripts\export_excel_results.py --project-root .
python plot_all_baselines.py
```

## 7. 统一 schema

时序和 EIS 数据统一为以下核心字段：

```text
dataset_id
source_family
cell_id
chemistry
nominal_temperature_c
test_type
record_type
source_file
cycle_index
step_index
timestamp_s
step_time_s
current_a
voltage_v
charge_capacity_ah
discharge_capacity_ah
charge_energy_wh
discharge_energy_wh
temperature_c
temperature_max_c
internal_resistance_ohm
frequency_hz
impedance_real_ohm
impedance_imag_ohm
soc
soh
quality_flag
```

注意：

- `Cycle_Index` 是测试仪程序循环编号，不自动等价于老化循环。
- 当前 SNL 数据的 `soh` 保持为空。
- SOC 代理值只有在明确记录积分起点、终点和容量基准后才能生成。
- 训练、验证和测试应按 `cell_id` 划分，不能随机按行划分。

## 8. 指定交付物

- `stanford49_manifest.csv`
- `snl_manifest.csv`
- `scripts/readers/read_stanford49_sample.py`
- `scripts/readers/read_snl_sample.py`
- `dataset_manifest_master.csv`
- `data_status_table.xlsx`
- `preprocessing_pipeline.py`
- `results_registry.csv`
- `plot_all_baselines.py`
- `figure_pack_week2/`

## 9. Stanford 49Ah 后续接入

将 Stanford 原始文件放入：

```text
data/raw/stanford49/
```

然后先运行：

```powershell
python scripts\readers\read_stanford49_sample.py "D:\Stanford数据文件"
```

待真实字段确认后，再更新 `stanford49_manifest.csv` 和候选字段映射。
