# SHEIN O1 · 爆品早知道

用商品上架时已有的信息预测五档动销潜力，并给出排序分和放行决策。项目比较 XGBoost 和轻量 T-JEPA + 表格 ResNet。两条路线共用特征、时间切分及决策规则，最后选择一个模型交付。

## 项目入口

| 路径 | 用途 |
| --- | --- |
| `main.py` | 训练、时间验证、预测、打包 |
| `predict.py` | 主办方离线评测入口，从包内加载选定模型 |
| `src/`、`configs/` | Python 实现和两条路线的训练配置 |
| `notebooks/colab_experiments.ipynb` | 团队在 Colab 或本地发起实验和比较验证结果 |
| `docs/` | 数据与评估说明、方案报告和 AI 协作记录草稿 |
| `tests/` | 时间切分、提交格式及打包回归测试 |

## 准备

从官方 O1 页面下载资料包，在本地解压，使 `data/official/train.csv` 和 `data/official/evaluate.py` 可直接访问。赛事文件、训练出的权重和实验输出只保存在团队获准使用的位置。`data/`、`outputs/` 和 `model/` 已加入 Git 忽略清单。[O1 题面](https://careers.shein.cn/ai-challenge?topic=O1) · [使用条款](https://careers.shein.cn/ai-challenge#terms)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests -v
```

仅运行 XGBoost 或推理时使用 `requirements.txt`。PyTorch 用于训练神经模型，默认配置会在有 CUDA 时使用 GPU。两种模型的交付包都在 CPU 上运行。正式环境为 Python 3.9.6，数值依赖的版本见 `requirements.txt`。

## 比较并选择模型

```bash
python main.py validate --model xgboost --data-dir data/official --val-batch B05
python main.py validate --model tjepa_resnet --data-dir data/official --val-batch B05
```

每条命令在 B01–B04 上拟合，在 B05 上输出预测并运行资料包的官方评分器。比较 `outputs/<模型>/B05/official_report.txt` 中的客观总分和分项。默认配置下本次 CPU 验证的总分为 XGBoost **0.2886**、T-JEPA + 表格 ResNet **0.2061**。同切分的官方类目先验基线为 **0.0222**。以这次结果选择 XGBoost。[技术报告工作稿](docs/technical_report.md) · [评估细节](docs/data_and_evaluation.md)

## 全量训练、公开预测与终评打包

```bash
python main.py train --model xgboost --data-dir data/official
python main.py predict --model-dir outputs/xgboost/full/model --data-dir data/official --out outputs/submission_public.csv
python data/official/validate_submission.py --pred outputs/submission_public.csv --items data/official/test_public.csv
python main.py package --model-dir outputs/xgboost/full/model --out outputs/team_pkg.zip
```

全量模型使用 B01–B05。公开 CSV 覆盖 B06 全部商品。终评 ZIP 含根目录 `predict.py`、推理代码、运行说明和对应权重。用主办方脚本组装本地公开数据目录后，可验证打包后的入口与开发入口输出一致。

```bash
python data/official/make_local_datadir.py --src data/official --mode public --out outputs/public_data
python -m zipfile -e outputs/team_pkg.zip outputs/team_pkg
python outputs/team_pkg/predict.py --data-dir outputs/public_data --out outputs/package_predictions.csv
cmp outputs/submission_public.csv outputs/package_predictions.csv
```

正式提交还需要 PDF 方案报告和按官方模板填写的 AI 协作记录。仓库里的两份 Markdown 是工作稿，团队需补全真实分工、工时、核验记录及最终版本。[AI 协作记录草稿](docs/ai_collaboration.md) · [官网提交清单](https://careers.shein.cn/ai-challenge#rules)
