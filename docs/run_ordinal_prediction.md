# O1 序数 LightGBM 离线预测

在解压后的目录下运行以下命令。输入目录由主办方提供，包含无标签的 `test.csv`、店铺历史表和类目趋势表。

```bash
python3 predict.py --data-dir /path/to/data --out /path/to/submission.csv
```

模型在 CPU 上使用 LightGBM 4.5.0 和四份原生权重，分别估计动销等级达到 C、B、A、S 的概率。将四个累计概率按降序排列，再逐项相减得到五档概率。排序分按五档预期增益计算，放行决策按期望误判代价计算。程序输出 UTF-8 CSV，列为 `item_id,score,decision`。
