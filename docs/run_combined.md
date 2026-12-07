# O1 排序与放行组合模型

在解压后的代码包根目录执行预测。

```bash
python predict.py --data-dir /path/to/data --out /path/to/submission.csv
```

`test.csv` 提供待预测商品，`shop_hist_monthly.csv` 和 `category_trend.csv` 提供相应批次的店铺与类目快照。模型按 `item_id` 对齐两种输出。四个 320 轮序数 LightGBM 给出排序分。六轮预训练的宽度 16 T-JEPA 与表格 ResNet 以 NumPy 计算五档概率，比较放行和驳回的期望误判代价后输出决策。换一批商品运行同一条命令即可。

离线预测使用 CPU 单线程、Python 3.9.6、NumPy 1.26.4、pandas 2.2.3、SciPy 1.13.1、scikit-learn 1.5.2 与 LightGBM 4.5.0。推理只读取包内模型和上述输入。历史先验特征使用预先保存的训练折统计量。复现训练时，使用审查源码、其中的 README 和两个组件配置。
