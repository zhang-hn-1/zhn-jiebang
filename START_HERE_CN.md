# Stanford 49Ah + SNL 一步运行说明

## 一、最简单的使用方式

1. 解压整个工程包。
2. Stanford 49Ah 原始 ZIP 已经包含在工程中，不需要额外下载。
3. 有 SNL 数据时，把 SNL ZIP、CSV 或解压后的文件夹放到：

```text
datasets_put_here/snl/
```

4. Windows 双击：

```text
RUN_ALL.bat
```

首次运行会自动建立 `.venv`、安装依赖、导入数据、统一预处理、运行可用 baseline、登记结果并生成图片。

## 二、数据到底放在哪里

### Stanford 49Ah

已经放好：

```text
datasets_put_here/stanford49/stanford49_49Ah_raw.zip
```

程序默认使用包内已经准备好的 Stanford 中间数据，因此第一次运行不需要重新解析 52 MB 原始 GITT 数据。原始 ZIP 保留用于完整复现。

需要强制从原始 ZIP 重建时执行：

```powershell
.venv\Scripts\python.exe one_click.py --dataset stanford49 --rebuild-stanford
```

### SNL

放到：

```text
datasets_put_here/snl/
```

支持：

```text
SNL.zip
```

或直接放成对 CSV：

```text
SNL_..._LFP_..._timeseries.csv
SNL_..._LFP_..._cycle_data.csv
```

也支持把解压后的整个 SNL 文件夹放进去。程序会递归查找 CSV。

## 三、一键流程做了什么

```text
datasets_put_here
    ↓ 自动导入
 data/raw 与 data/interim
    ↓ reader 和字段映射
 data/processed
    ↓ 机器学习、深度学习、物理模型
 results/runs
    ↓ 自动登记与绘图
 results/results_registry.csv
 figures/figure_pack_week2
```

### Stanford 输出

```text
data/processed/stanford49/
├── timeseries.csv.gz
├── pulses.csv.gz
├── metadata.json
├── issues.json
└── preprocessing_report.json
```

### SNL 输出

数据到位后生成：

```text
data/processed/snl/
├── timeseries.csv.gz
├── cycles.csv.gz
├── metadata.json
├── issues.json
└── preprocessing_report.json
```

## 四、三类方法如何读取同一份数据

### 机器学习

```python
import pandas as pd
from battery_bench.datasets import WindowConfig, make_soc_feature_table

frame = pd.read_csv("data/processed/stanford49/timeseries.csv.gz")
features = make_soc_feature_table(
    frame[frame["profile_id"].notna()],
    WindowConfig(window_length=120, stride=10),
)
```

运行现成 SOC 随机森林：

```powershell
.venv\Scripts\python.exe experiments/run_soc_baseline.py
```

运行 SNL SOH 随机森林：

```powershell
.venv\Scripts\python.exe experiments/run_soh_baseline.py
```

### 深度学习

先安装：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dl.txt
```

再运行：

```powershell
.venv\Scripts\python.exe experiments/run_lstm_soc_baseline.py --epochs 20
```

也可以运行：

```text
RUN_WITH_LSTM.ps1
```

### 传统物理方法

安时积分 baseline：

```powershell
.venv\Scripts\python.exe experiments/run_physics_soc_baseline.py
```

代码接口：

```python
from battery_bench.models.physics import CoulombCounter, GITTR0Lookup, FirstOrderECMEKF
```

## 五、只做预处理

双击：

```text
RUN_PREPROCESS_ONLY.bat
```

或执行：

```powershell
.venv\Scripts\python.exe one_click.py --dataset auto --skip-baselines
```

## 六、关键目录

```text
battery_soc_soh_one_click/
├── datasets_put_here/       用户只需要把原始数据放这里
│   ├── stanford49/
│   └── snl/
├── data/raw/                自动导入后的原始数据，只读
├── data/interim/            中间清洗结果
├── data/processed/          所有模型统一读取的位置
├── battery_bench/           统一 reader、schema、模型接口
├── experiments/             可直接运行的 baseline
├── manifests/               数据清单
├── results/                 实验结果与总登记表
├── figures/                 自动生成图片
├── one_click.py             一键总入口
├── RUN_ALL.bat              Windows 一键入口
└── RUN_ALL.ps1              PowerShell 一键入口
```

## 七、数据划分原则

Stanford：

```text
训练：profile 1 至 5
验证：profile 6
测试：profile 7
```

SNL：

```text
按 cell_id 划分训练、验证和测试
```

禁止把同一 profile 的相邻时间点或同一 SNL 电芯的不同循环随机拆到训练集和测试集。

## 八、常见问题

### 运行后只处理 Stanford

说明 `datasets_put_here/snl/` 中还没有可识别的 SNL 文件。Stanford 会正常完成，SNL 会被跳过。

### SNL 找不到文件

确认文件名同时满足：

```text
包含 LFP
包含 timeseries 或 cycle_data
扩展名为 csv
```

### 想从头重建 Stanford

```powershell
.venv\Scripts\python.exe one_click.py --dataset stanford49 --rebuild-stanford
```

### 不想重复安装依赖

第一次运行后直接执行：

```powershell
.venv\Scripts\python.exe one_click.py
```

---

## 已集成数据图片和绘图代码

本版本已经把 Stanford 图片放入：

```text
figures/figure_pack_week2/
```

重新生成全部图片可直接双击：

```text
RUN_FIGURES_ONLY.bat
```

或者执行：

```bash
python generate_all_figures.py
```

更完整的目录说明见 `DATA_AND_FIGURES_README_CN.md`。
