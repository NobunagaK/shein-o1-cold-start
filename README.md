# SHEIN O1 · 爆品早知道

用商品上架时已有的信息预测五档动销潜力，并给出排序分和放行决策。项目在相同上架时点、时间切分及决策规则下比较五条路线，包括 XGBoost、MLP、FT-Transformer，以及同一字段编码器与表格 ResNet 有无 JEPA 预训练的两种配方。最终只交付一个模型。XGBoost 调用开源库的 `xgboost.train()`。轻量 T-JEPA 参考论文架构，在本项目中用 PyTorch 从随机权重训练，评测时使用 NumPy 推理。

在 Colab 的「文件 → 上传笔记本」中打开仓库的 `notebooks/colab_experiments.ipynb`，选择 GPU 运行时并依次运行。首次使用可按笔记本提示选择私有仓库的源码 ZIP 和官方 `O1.zip`，也可填写本地或已挂载的私有目录。希望跨会话续跑时，将输出目录指向团队可用的持久存储。

## 项目入口

| 路径 | 用途 |
| --- | --- |
| `main.py` | 数据质检、调参、验证、训练、预测及源码打包 |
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

## 复现早期 XGBoost 与 T-JEPA 搜索

```bash
python main.py audit --data-dir data/official --out outputs/data_quality.json
python main.py tune --model xgboost --data-dir data/official --output-dir outputs
python main.py tune --model tjepa_resnet --data-dir data/official --output-dir outputs
python main.py validate --model xgboost --data-dir data/official --val-batch B05 --config outputs/tuning_xgboost/best_config.json
python main.py validate --model tjepa_resnet --data-dir data/official --val-batch B05 --config outputs/tuning/best_config.json
```

XGBoost 从 `configs/xgboost_search.json` 中的 18 个候选选择（首轮 14 个，加上固定特征与树形设置的 4 个较短轮数），结果位于 `outputs/tuning_xgboost/`。原始配置有 140 轮、700 棵树，扩展搜索覆盖 140–400 轮、深度 4–8、每棵 12–48 叶的上限，以及不同采样和正则强度。T-JEPA 在 CPU 搜索中逐一比较 `configs/tjepa_search.json` 的 16 个候选。每个候选在 B01–B02 上拟合并给 B03 打分，再在 B01–B03 上拟合并给 B04 打分。按两批官方客观总分的均值选出配置，写入 `outputs/tuning/best_config.json`。每折单独保留训练权重、预测和官方报告。可用 `--budget-minutes 10` 设置调参软时限。基线始终完成两折，之后到期只保留进行中的单折和可用缓存，排名只统计已完成两折的候选。B05 比较和全量重训另计。首次跑通流程可给 `tune` 加 `--max-trials 2`。恢复默认试验数后，命令会复用通过校验的已完成试验。

Colab 选择 GPU 运行时后，默认改用 `configs/tjepa_search_gpu.json`。该搜索保留小模型对照，优先测试约 127 万和 189 万参数的候选。默认给 GPU 搜索 30 分钟软预算，可以用 `O1_BUDGET_MINUTES` 调整。`training_metrics.json` 逐折记录实际训练设备、训练秒数、推理参数量和 CUDA 峰值显存；官方 CPU 运行限制单独以预测包复核。

B03、B04 两折中，XGBoost 的最佳档为 260 轮（均分 **0.27395**），T-JEPA 的最佳档为 97,141 个推理参数（均分 **0.22390**）。在这两条路线的早期 B05 对照中，T-JEPA 得 **0.2996**，260 轮 XGBoost 得 **0.2975**。模型排名随时间批次改变，B06 公开集没有发布标签。可直接用 `configs/tjepa_selected.json` 与 `configs/xgboost_selected.json` 复现两个获选配置，也可在自己的环境重跑搜索。训练配置和两阶段分数见报告。[技术报告工作稿](docs/technical_report.md) · [预处理与时间切分](docs/data_and_evaluation.md)

## 保留两个模型家族各五档

```bash
python main.py capacity --model tjepa_resnet --data-dir data/official --output-dir outputs
python main.py capacity --model xgboost --data-dir data/official --output-dir outputs --config configs/xgboost_selected.json
python main.py bundle --output-dir outputs
```

T-JEPA 命令在 B01–B05 的全部 20,000 件有标签商品上分别训练嵌入宽度 16、32、48、64、96 的五个模型，分别保存完整配置、训练资源记录、特征编码及 CPU 推理权重。每个模型均使用历史先验和 3 轮联合微调。`outputs/capacity/summary.csv` 的 `model_dir` 是相对于该清单目录的路径。重新执行时，已完成的配置经过文件校验后可复用。调参的分钟预算只影响搜索，五档全量训练另计。全部完成后，`outputs/capacity/all_five_packages.zip` 内按宽度保存五个可独立运行的 CPU 推理包、对应训练配置和资源实测记录，可一次下载。合集中的 `width_96/team_pkg.zip` 可独立解压，按包内 `RUN.md` 预测，其余档位的用法相同。官方终评使用单个胜出模型的 `team_pkg.zip`。

XGBoost 使用相同的特征、学习率、树深及种子。一次训练 400 轮，从中导出第 140、200、260、320、400 轮的模型，每多一轮增加五棵树。单独训练到相同轮数可复现相同的树和概率。树模型的清单位于 `outputs/tree_capacity/summary.csv`，家族包为 `outputs/tree_capacity/all_five_tree_packages.zip`。

`outputs/all_ten_model_packages.zip` 包含两组权重。在集合中可用 `xgboost/round_260/team_pkg.zip` 取出最佳树模型，用 `tjepa_resnet/width_16/team_pkg.zip` 取出原六轮预训练的小档模型。已完成训练时可以直接使用这些包。Colab notebook 可用于复现实验、检查每个阶段的输出，并在选定配置相同时复用已有全量模型。

## 可选研究：MLP 与 FT-Transformer

在 Colab 首个配置单元将 `RUN_CONTROLS` 的默认值改为 `"1"`，或在运行前设置环境变量 `O1_RUN_CONTROLS=1`，即可运行两组五档对照。只做这项研究时，执行配置、资料装载、依赖安装和研究单元即可。命令行用法如下。

```bash
python main.py controls --model mlp --data-dir data/official --output-dir outputs/control_study
python main.py controls --model ft_transformer --data-dir data/official --output-dir outputs/control_study
python -m src.control_archive --study-dir outputs/control_study --out outputs/O1_control_models.zip
```

每种架构用 B03、B04 的官方总分均值从五档中选一档，同分选较小档。程序先写入该架构的 `selection.json`，再用 B05 检验选中档。最后，各档都用 B01–B05 的 20,000 件商品重训。十个全量研究模型可从 `O1_control_models.zip` 取回。正式交付使用下文五路线选型生成的 `team_pkg.zip`。

### 复现四个家族全部五档的 B05 回顾评估

在已安装训练依赖的环境中运行下面的命令。请指定一个新的输出目录。命令使用 CPU 复现原实验，每档在 B01–B04 上拟合后，用官方评分器计算 B05 得分。

```bash
CUDA_VISIBLE_DEVICES="" python main.py review-b05 --data-dir data/official --output-dir outputs/b05_review
```

XGBoost 共训练 400 轮，并评估 140、200、260、320、400 轮的前缀。T-JEPA 使用原五种嵌入宽度，MLP 和 FT-Transformer 使用 B03、B04 实验时已确定的架构。运行后，`outputs/b05_review/summary.csv` 列出 20 个官方客观总分及各档完整评分报告的相对路径。该目录保留原四家族回顾结果。

## 五档预训练消融与最终选型

相同宽度下，共用相同架构、特征、种子、12 轮分类头训练和 3 轮联合微调。零轮配置直接从同种子编码器开始训练，六轮配置先进行 JEPA 掩码预训练。下面的命令会重跑这两种配方的五档，分别记录 B03/B04/B05 预测、官方分数、全量权重和 B06 预测。训练较久，可以使用同一专用输出目录续跑。其他三条路线的官方得分取自 `configs/pretraining_references.json`，程序会核对相同的官方数据和评分器。

```bash
CUDA_VISIBLE_DEVICES="" python main.py pretrain-study --data-dir data/official --output-dir outputs/pretraining_comparison
```

各家族先按 B03、B04 等权均分选档，同分时取小档。五个入选档再按 B05 官方分、开发均分排序。若两者均相同，依次优先 XGBoost、零轮编码器、六轮编码器、MLP、FT-Transformer。`summary.csv` 展示全部 25 档，`selection.json` 记录五个入选档及最终选择，`selected_config.json` 是此次重跑的获选配置。已发布实验的五路线选型记录和最终配置在仓库的 `configs/final_selection.json` 与 `configs/final_selected.json` 中。

这次选中的配置为宽度 16、97,141 个推理参数的零预训练编码器与表格 ResNet。它的开发均分是 **0.23740**，B05 得分是 **0.3086**。六轮预训练的入选档同为宽度 16，对应得分为 0.22390 和 0.2996。

## 全量训练、公开预测与终评打包

```bash
CUDA_VISIBLE_DEVICES="" python main.py train --model tjepa_resnet --data-dir data/official --config configs/final_selected.json --output-dir outputs/final
python main.py predict --model-dir outputs/final/tjepa_resnet/full/model --data-dir data/official --out outputs/submission_public.csv
python data/official/validate_submission.py --pred outputs/submission_public.csv --items data/official/test_public.csv
python main.py package --model-dir outputs/final/tjepa_resnet/full/model --out outputs/team_pkg.zip
python main.py source --out outputs/review_source.zip
```

Colab 默认读取已发布的五路线选型记录，在 CPU 上复现获选配置。设置 `O1_RUN_PRETRAIN_STUDY=1` 可重做配对实验并打包此次选出的模型。

`review_source.zip` 供审查训练、调参和预处理实现，包含 `main.py`、Python 源码、测试、配置、文档及清空输出的笔记本。

全量模型使用 B01–B05。公开 CSV 覆盖 B06 全部商品。终评 ZIP 含根目录 `predict.py`、推理代码、运行说明和对应权重。用主办方脚本组装本地公开数据目录后，可验证打包后的入口与开发入口输出一致。

```bash
python data/official/make_local_datadir.py --src data/official --mode public --out outputs/public_data
python -m zipfile -e outputs/team_pkg.zip outputs/team_pkg
python outputs/team_pkg/predict.py --data-dir outputs/public_data --out outputs/package_predictions.csv
cmp outputs/submission_public.csv outputs/package_predictions.csv
```

正式提交还需要 PDF 方案报告和按官方模板填写的 AI 协作记录。仓库里的两份 Markdown 是工作稿，团队需补全真实分工、工时、核验记录及最终版本。仓库中的 `docs/ai_collaboration.md` 供团队单独填写。[官网提交清单](https://careers.shein.cn/ai-challenge#rules)
