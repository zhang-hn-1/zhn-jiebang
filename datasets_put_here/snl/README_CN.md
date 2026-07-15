# SNL 数据放置位置

把下载到的 SNL 文件放在本目录。支持三种放法：

## 放法一：直接放 CSV

```text
datasets_put_here/snl/
├── SNL_18650_LFP_25C_0-100_0.5-1C_x_timeseries.csv
└── SNL_18650_LFP_25C_0-100_0.5-1C_x_cycle_data.csv
```

## 放法二：放一个包含 CSV 的 ZIP

```text
datasets_put_here/snl/SNL.zip
```

## 放法三：放解压后的文件夹

```text
datasets_put_here/snl/SNL/
└── ...CSV files...
```

程序会递归查找文件，所以 CSV 可以位于子文件夹中。

必须满足：

1. 同一电芯同时存在 `timeseries` 和 `cycle_data` 文件。
2. 文件名中包含 `LFP`，因为本工程默认只处理 SNL 的 LFP 子集。
3. 至少两只有效电芯，才能进行按电芯划分的 SOH 训练和测试。

放好后双击工程根目录的 `RUN_ALL.bat`。
