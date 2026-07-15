# Stanford 49Ah 数据放置位置

最终包已经附带原始数据：

```text
stanford49_49Ah_raw.zip
```

正常使用时不需要再放任何 Stanford 文件。若以后替换数据，把新的原始 ZIP 放在本目录，并删除或移走旧 ZIP，然后运行：

```powershell
.venv\Scripts\python.exe one_click.py --dataset stanford49 --rebuild-stanford
```

ZIP 解压后应能找到：

```text
const_current_data/
real_world_data/
GITT_data/
```
