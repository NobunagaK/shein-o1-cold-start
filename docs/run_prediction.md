# O1 离线预测

解压代码包，从含有 `predict.py` 的目录执行下列命令。将路径替换为评测机提供的数据目录和输出文件。

```bash
python3 predict.py --data-dir /path/to/data --out /path/to/submission.csv
```

程序读取数据目录中的 `test.csv`、`shop_hist_monthly.csv`、`category_trend.csv` 及代码包内 `model/` 的配置和权重。使用赛事指定的 Python 3.9.6 CPU 环境离线推理。输出使用 UTF-8，每件商品一行，列名为 `item_id,score,decision`。
