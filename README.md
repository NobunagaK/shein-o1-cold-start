# SHEIN O1 · 爆品早知道

## 初赛提交文件

本队为「树模型与 T-JEPA」。最终方案用第 4 档 LightGBM（每个阈值 320 轮）给新品排序，用第 1 档 T-JEPA + 表格 ResNet（97,141 个推理参数）决定放行或驳回。以下四份文件已完成核验，初赛视频选「不提交」。

| 问卷栏位 | 文件 |
| --- | --- |
| 方案报告（含完整项目源码） | [O1_report_and_source.zip](submission/O1_report_and_source.zip) |
| AI 协作记录 | [O1_AI_collaboration.docx](submission/O1_AI_collaboration.docx) |
| O1 公开测试集预测结果 | [submission_public.csv](submission/submission_public.csv) |
| O1 隐藏榜代码包 | [team_pkg.zip](submission/team_pkg.zip) |

报告包根目录的 `README.md` 是阅读入口，另附技术报告 PDF 和训练源码 `review_source.zip`。主办方运行 `team_pkg.zip` 内的 `predict.py`。完整对照实验记录、30 档榜单和各文件校验值见[交付版本](https://github.com/NobunagaK/shein-o1-cold-start/releases/tag/o1-tree-jepa-v1)。

## 最终交付组合

每件商品的 `score` 来自 320 轮序数 LightGBM，`decision` 来自宽度 16、预训练 6 轮的 T-JEPA + 表格 ResNet。两个组件使用相同的 B01–B05 共 20,000 件商品分别拟合。按商品 ID 对齐输出，无额外训练的融合权重或阈值。

| 本地校验批次 | 单树 | 组合 |
| --- | ---: | ---: |
| B03 | 0.2302 | 0.2284 |
| B04 | 0.2267 | 0.2262 |
| B03/B04 均分 | 0.22845 | 0.22730 |
| B05 | 0.3285 | 0.3301 |

组合是在看过 B05 后按指定方案选择的。0.3301 是本地回顾分。我们在本地用 B06 校验格式、组件输出和重复运行。B06 的公开榜成绩由主办方计算。组合预测保留原树模型每个分值和原神经模型每个决策，相对单树改变了 322 个决策。B07 得分由主办方评测。[组合配置](configs/final_selection.json)

### 复现提交文件

如需逐字节重建报告内已归档的 `review_source.zip`，请在源码标签 `o1-tree-jepa-v1` 下运行本节命令。源码打包会收录对应版本的 README.md。

先按下文准备官方数据和训练依赖。在 CPU 上分别复训两个原始组件，再导出统一的推理包。如果已经持有这两个全量模型，可直接运行第三条命令，将参数指向已有模型目录。

```bash
python main.py train --model ordinal_lightgbm --config configs/final_selected.json --data-dir data/official --output-dir outputs/components
CUDA_VISIBLE_DEVICES="" python main.py train --model tjepa_resnet --config configs/tjepa_selected.json --data-dir data/official --output-dir outputs/components
python main.py package-combo --score-model-dir outputs/components/ordinal_lightgbm/full/model --decision-model-dir outputs/components/tjepa_resnet/full/model --out outputs/team_pkg.zip
python main.py source --out outputs/review_source.zip
python data/official/make_local_datadir.py --src data/official --mode public --out outputs/public_data
python -m zipfile -e outputs/team_pkg.zip outputs/combined_pkg
python outputs/combined_pkg/predict.py --data-dir outputs/public_data --out outputs/submission_public_local.csv
python data/official/validate_submission.py --pred outputs/submission_public_local.csv --items outputs/public_data/test.csv
```

官方环境使用 Python 3.9.6 和 `requirements.txt` 中的固定推理依赖。训练神经网络时另需 PyTorch。正式公开 CSV 采用相同依赖的单核 CPU 离线容器中的输出。其他系统数学库可使原生 LightGBM 的分值出现末位浮点差异。[离线运行说明](docs/run_combined.md)

### 复核 B03、B04、B05

以 B05 为例，分别在 B01–B04 拟合并给 B05 打分，然后将两个组件的原生预测传给官方评分器。B03、B04 换用对应的批次；已有该折预测时直接执行最后一条命令。

```bash
python main.py validate --model ordinal_lightgbm --config configs/final_selected.json --data-dir data/official --val-batch B05 --output-dir outputs/folds
CUDA_VISIBLE_DEVICES="" python main.py validate --model tjepa_resnet --config configs/tjepa_selected.json --data-dir data/official --val-batch B05 --output-dir outputs/folds
python -m src.combo_validation --data-dir data/official --val-batch B05 --score-csv outputs/folds/ordinal_lightgbm/B05/predictions.csv --decision-csv outputs/folds/tjepa_resnet/B05/predictions.csv --output-dir outputs/combined_B05
```

## 单模型研究与历史选型

用商品上架时已有的信息预测五档动销潜力，并给出排序分和放行决策。项目在相同上架时点、时间切分及决策规则下比较六条路线，包括序数 LightGBM、XGBoost、MLP、FT-Transformer，以及同一字段编码器与表格 ResNet 有无 JEPA 预训练的两种配方。该阶段分别比较单模型。XGBoost 调用开源库的 `xgboost.train()`。轻量 T-JEPA 参考论文架构，在本项目中用 PyTorch 从随机权重训练，评测时使用 NumPy 推理。作为组合排序组件的序数 LightGBM 使用四个累积等级分类器，训练和推理均可在 CPU 上运行。

在 Colab 的「文件 → 上传笔记本」中打开仓库的 `notebooks/colab_experiments.ipynb`，选择 GPU 运行时并依次运行。首次使用可按笔记本提示选择私有仓库的源码 ZIP 和官方 `O1.zip`，也可填写本地或已挂载的私有目录。希望跨会话续跑时，将输出目录指向团队可用的持久存储。

## 项目入口

| 路径 | 用途 |
| --- | --- |
| `main.py` | 数据质检、调参、验证、训练、预测及源码打包 |
| `src/combo_entry.py` | 打包为最终组合的顶层 `predict.py`，供主办方在 B07 调用 |
| `src/`、`configs/` | 六类模型的实现、训练与选型配置 |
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

T-JEPA 命令在 B01–B05 的全部 20,000 件有标签商品上分别训练嵌入宽度 16、32、48、64、96 的五个模型，分别保存完整配置、训练资源记录、特征编码及 CPU 推理权重。每个模型均使用历史先验和 3 轮联合微调。`outputs/capacity/summary.csv` 的 `model_dir` 是相对于该清单目录的路径。重新执行时，已完成的配置经过文件校验后可复用。调参的分钟预算只影响搜索，五档全量训练另计。全部完成后，`outputs/capacity/all_five_packages.zip` 内按宽度保存五个可独立运行的 CPU 推理包、对应训练配置和资源实测记录，可一次下载。合集中的 `width_96/team_pkg.zip` 可独立解压，按包内 `RUN.md` 预测，其余档位的用法相同。最终提交的组合推理包见本页「初赛提交文件」。

XGBoost 使用相同的特征、学习率、树深及种子。一次训练 400 轮，从中导出第 140、200、260、320、400 轮的模型，每多一轮增加五棵树。单独训练到相同轮数可复现相同的树和概率。树模型的清单位于 `outputs/tree_capacity/summary.csv`，家族包为 `outputs/tree_capacity/all_five_tree_packages.zip`。

`outputs/all_ten_model_packages.zip` 包含两组权重。在集合中可用 `xgboost/round_260/team_pkg.zip` 取出最佳树模型，用 `tjepa_resnet/width_16/team_pkg.zip` 取出原六轮预训练的小档模型。已完成训练时可以直接使用这些包。Colab notebook 可用于复现实验、检查每个阶段的输出，并在选定配置相同时复用已有全量模型。

## 可选研究：MLP 与 FT-Transformer

在 Colab 首个配置单元将 `RUN_CONTROLS` 的默认值改为 `"1"`，或在运行前设置环境变量 `O1_RUN_CONTROLS=1`，即可运行两组五档对照。只做这项研究时，执行配置、资料装载、依赖安装和研究单元即可。命令行用法如下。

```bash
python main.py controls --model mlp --data-dir data/official --output-dir outputs/control_study
python main.py controls --model ft_transformer --data-dir data/official --output-dir outputs/control_study
python -m src.control_archive --study-dir outputs/control_study --out outputs/O1_control_models.zip
```

每种架构用 B03、B04 的官方总分均值从五档中选一档，同分选较小档。程序先写入该架构的 `selection.json`，再用 B05 检验选中档。最后，各档都用 B01–B05 的 20,000 件商品重训。十个全量研究模型可从 `O1_control_models.zip` 取回。六路线的分项结果见下文。

### 复现四个家族全部五档的 B05 回顾评估

在已安装训练依赖的环境中运行下面的命令。请指定一个新的输出目录。命令使用 CPU 复现原实验，每档在 B01–B04 上拟合后，用官方评分器计算 B05 得分。

```bash
CUDA_VISIBLE_DEVICES="" python main.py review-b05 --data-dir data/official --output-dir outputs/b05_review
```

XGBoost 共训练 400 轮，并评估 140、200、260、320、400 轮的前缀。T-JEPA 使用原五种嵌入宽度，MLP 和 FT-Transformer 使用 B03、B04 实验时已确定的架构。运行后，`outputs/b05_review/summary.csv` 列出 20 个官方客观总分及各档完整评分报告的相对路径。该目录保留原四家族回顾结果。

## 五档预训练消融与前五个家族的选型

相同宽度下，共用相同架构、特征、种子、12 轮分类头训练和 3 轮联合微调。零轮配置直接从同种子编码器开始训练，六轮配置先进行 JEPA 掩码预训练。下面的命令会重跑这两种配方的五档，分别记录 B03/B04/B05 预测、官方分数、全量权重和 B06 预测。训练较久，可以使用同一专用输出目录续跑。其他三条路线的官方得分取自 `configs/pretraining_references.json`，程序会核对相同的官方数据和评分器。

```bash
CUDA_VISIBLE_DEVICES="" python main.py pretrain-study --data-dir data/official --output-dir outputs/pretraining_comparison
```

各家族先按 B03、B04 等权均分选档，同分时取小档。五个入选档再按 B05 官方分、开发均分排序。若两者均相同，依次优先 XGBoost、零轮编码器、六轮编码器、MLP、FT-Transformer。`summary.csv` 展示全部 25 档，`selection.json` 记录五个入选档及最终选择，`selected_config.json` 是此次重跑的获选配置。原五路线的选型记录和获选配置保存在 `configs/five_family_selection.json` 与 `configs/five_family_selected.json`。

这五条路线中选中的配置为宽度 16、97,141 个推理参数的零预训练编码器与表格 ResNet。它的开发均分是 **0.23740**，B05 得分是 **0.3086**。六轮预训练的入选档同为宽度 16，对应得分为 0.22390 和 0.2996。

## 序数 LightGBM 排序组件的选型记录

使用官方 LightGBM 4.5.0 训练四个二元模型，分别估计商品等级至少达到 C、B、A、S 的概率。每个模型最多训练 400 轮，各保留 140、200、260、320、400 轮的前缀。在新的输出目录执行以下命令，可得到第六家族五档 B03、B04、B05 官方评分和全量训练的 B06 预测，再与原五家族比较。若已重跑上节研究，可追加 `--five-family-selection outputs/pretraining_comparison/selection.json` 使用当次前五家族的结果。

```bash
python main.py ordinal-study --data-dir data/official --output-dir outputs/ordinal_study
```

开发折先锁档，保留原始研究结论。`outputs/ordinal_study/selection.json` 记录 B03、B04 的最高均分 **0.23615**，对应 400 轮。`six_family_development_selection.json` 记录这档和另五个家族各自开发胜档的 B05 比较。400 轮得 **0.3121**，在六个锁定档中排第一。`summary.csv` 列出全部序数档结果。

排序组件按回看 B05 后指定的 **320 轮**。该档在 B03 得 0.2302，在 B04 得 0.2267，两折均分 **0.22845**，B05 得 **0.3285**。B05 参与了这次容量选择，其分数属于本地回顾结果。运行命令会把最终选择、五档 B05、原 400 轮锁定结果写入 `six_family_selection.json`，并导出 320 轮的 `selected_config.json`。项目自带同样的最终配置和记录。[320 轮配置](configs/final_selected.json) · [排序组件选择依据](configs/ordinal_component_selection.json) · [开发折锁定的六家族比较](configs/six_family_development_selection.json)

## 原独立树模型的复现记录

```bash
python main.py train --model ordinal_lightgbm --data-dir data/official --config configs/final_selected.json --output-dir outputs/final
python main.py predict --model-dir outputs/final/ordinal_lightgbm/full/model --data-dir data/official --out outputs/tree_only_public_local.csv
python data/official/validate_submission.py --pred outputs/tree_only_public_local.csv --items data/official/test_public.csv
python main.py package --model-dir outputs/final/ordinal_lightgbm/full/model --out outputs/tree_only.zip
python main.py source --out outputs/review_source.zip
```

Colab 默认使用 320 轮配置复现排序组件，并另行训练组合的决策组件。每个阈值训练 320 轮，四个阈值共 1,280 棵树。设置 `O1_RUN_ORDINAL_STUDY=1` 可重做序数五档和两份选型记录。设置 `O1_RUN_PRETRAIN_STUDY=1` 可先重做预训练配对，再加入序数模型比较。

`review_source.zip` 包含训练、预测、调参与预处理的 Python 源码，以及测试、配置、文档和清空输出的笔记本。全量训练使用 B01–B05 的 20,000 件商品。下面两条预测路径可在同一运行环境逐字节比较。

```bash
python data/official/make_local_datadir.py --src data/official --mode public --out outputs/public_data
python -m zipfile -e outputs/tree_only.zip outputs/tree_only
python outputs/tree_only/predict.py --data-dir outputs/public_data --out outputs/package_predictions.csv
cmp outputs/tree_only_public_local.csv outputs/package_predictions.csv
```

原独立树版本的 `submission_public.csv` 采用在 Python 3.9.6、LightGBM 4.5.0、glibc 2.28 的单核离线容器中运行打包入口的输出。两个独立容器生成了相同的 3,000 行，SHA-256 为 `b62b91ac8abed79cd5988fe88b3a1c10285b0ffcebce5431266b09719575e464`。在原研究宿主独立训练 320 轮可逐字节复现旧档的全部树和预测。四份权重文件只在训练轮数元数据上有区别，原研究从 400 轮截取前 320 轮，独立训练直接拟合 320 轮。宿主 CSV 的 SHA-256 为 `2f1ec83c4f0b0ee29a509306a558dd3bec435f1b9818495699be5fa67a736dde`。系统数学库舍入差异使一个分值的十进制表示相差 0.00000000000000003。两份预测的商品排序和放行决策全部一致。
