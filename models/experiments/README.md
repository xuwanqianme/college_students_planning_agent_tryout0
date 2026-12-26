# 实验包与可视化面板（state_model_v2）

本目录把本次模型改进的**数据切分、基线、候选模型、超参数、验证/测试结果**整理成一个可审阅、可继续调参的包。所有内容由 `src/ml/experiment_report.py` 从 `models/` 下的最终 artifacts 生成；它不会重新训练，也不会触碰测试集。

## 1. 先看什么

| 文件 | 用途 |
| --- | --- |
| `experiment_report.md` | **完整中文实验报告**：切分、基线、Ridge/GBDT 超参、Huber/recency、残差建模、个人基线、hybrid、冷启动、验证/测试结果、目标达成与诚实结论。 |
| `dashboard.html` | **离线可视化面板**（双击打开，无需服务器/网络）。 |
| `experiments.csv` | 扁平实验表，可直接用 Excel 打开；未选中的候选测试列为空（只报告验证集）。 |
| `experiments.json` | 面板与报告的结构化数据源。 |
| `hpo_search.json` | GBDT 超参搜索（physical/cognitive，单 seed，验证 + 时间外推）。 |
| `historical.json` | 上一版 v1 结果、约束澄清前的纯 r14 诊断结果。 |
| `val_predictions.json` | 验证集逐人标签 / GBDT / r14 预测，用于面板滑块实时重算 ppMAE。 |
| `ui_config.example.json` | 可调训练配置示例（复现最终配置的 validation-only 运行）。 |
| `runs/` | 新实验输出目录（`scripts/train.py` 默认写到这里）。 |

相关最终产物：`../metrics.json`、`../model_card.json`、`../predictions_test.csv`、`../feature_importance.csv`、`../seed_stability.csv`、`../state_model.joblib`；图在 `../plots/`。

## 2. 可视化面板怎么用

直接双击 `dashboard.html`（或拖进浏览器）。面板包含：

1. **最终结果概览**：三个目标的选中模型、验证/测试 ppMAE、个人 7 日/全局中位数基线、冷启动状态。
2. **数据切分**：train/validation/known-user test/new-user test/new_user_other/demo_only 的行数、人数、日期范围、目标均值、用途。
3. **候选模型与超参**（按目标切换）：
   - 基线、Ridge、GBDT、hybrid 各权重、个人基线、冷启动候选的验证 ppMAE；
   - 只对最终选中的候选/基线显示测试 ppMAE（测试集只评估一次）；
   - 选中模型配置、hybrid 配置；
   - GBDT 超参搜索表（physical/cognitive）或睡眠专项实验（r14/r7、时间外推、残差建模）；
   - **Hybrid 权重滑块**：w 从 0 到 1，实时用验证集重算 `w×GBDT + (1−w)×个人14日中位数` 的 ppMAE；只有最终选中的 w 显示测试结果；
   - **冷启动常数滑块**：c 从 1 到 5，实时用 history-masked 验证集重算常数预测的 ppMAE；只有最终选中的 c 显示测试结果。
4. **测试集结果**：最终方案 vs 基线、v1 → v2 改进前后对比。
5. **调整训练**：勾选 GBDT 候选池、添加自定义配置、改 hybrid 权重/seeds/阈值，生成 JSON 配置与可直接粘贴到 PowerShell 的命令；可下载 `config.json`。
6. **加载新 run**：跑完一次实验后，选择该 run 的 `metrics.json`，面板会对比其验证/测试 ppMAE 与最终模型。validation-only run 的测试列显示“未评估”，这是预期行为。

> 面板是纯静态文件，不会自动触发训练；训练通过生成的 PowerShell 命令在本地运行。

## 3. 可调训练（命令行）

从项目根目录运行：

```powershell
# 1) 复现最终模型（会评估测试集一次；覆盖 models/）
& 'D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe' scripts\train.py

# 2) 探索新配置（不碰测试集，输出到 models/experiments/runs/<name>/）
& 'D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe' scripts\train.py `
  --config models\experiments\ui_config.example.json `
  --validation-only

# 3) 确认方案后，做一次完整测试评估（写到 run 目录，不覆盖最终 models/）
& 'D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe' scripts\train.py `
  --config models\experiments\runs\my_run\config.json
```

`scripts/train.py` 参数：

| 参数 | 说明 |
| --- | --- |
| `--config PATH` | JSON 配置；字段见下表。 |
| `--output-dir DIR` | 产物目录；默认 `models/`。 |
| `--name NAME` | 运行名；未给 `--output-dir` 时默认写到 `models/experiments/runs/<name>/`。 |
| `--validation-only` | **跳过测试集**；推荐用于调参。未给 `--output-dir` 时不会覆盖 `models/`。 |
| `--make-plots` | 同时生成 matplotlib 图（需要兼容的解释器；通常用 `scripts/make_plots.py`）。 |

配置字段（全部可选，缺省用最终 v2 配置）：

| 字段 | 含义 |
| --- | --- |
| `gbdt_configs` | GBDT 候选配置列表；每个目标都会评估这些配置，按验证集选最佳，再对 `seeds` 做平均。 |
| `hybrid_weights` | GBDT + 个人 14 日中位数的模型权重候选（如 `[0.85, 0.90, 0.95]`）。 |
| `seeds` | GBDT 随机种子列表。 |
| `ridge_alphas` | Ridge 正则 alpha 候选。 |
| `cold_gbdt_config` | 冷启动上下文 GBDT 配置（只用 `COLD_START_KEEP`）。 |
| `gbdt_over_ridge_margin` | GBDT/hybrid 需比 Ridge 好多少才替换 Ridge（默认 0.005）。 |
| `hybrid_over_gbdt_margin` | hybrid 需比纯 GBDT 好多少才替换纯 GBDT（默认 0.001）。 |
| `cold_model_over_global_median_margin` | 冷启动上下文模型需比全局中位数好多少才替换（默认 0.01）。 |
| `validation_only` | 是否跳过测试集。 |
| `name` / `output_dir` | 运行名与输出目录（命令行参数优先）。 |

GBDT 配置字段：`max_depth`、`learning_rate`、`n_estimators`、`min_samples_leaf`、`min_samples_split`、`l2`、`subsample`、`max_features`、`n_iter_no_change`、`tol`、`loss`（`squared` 或 `huber`）、`huber_delta`、`weight_decay`（按年指数衰减的 recency 样本权重）。

## 4. 选择规则（本包所有结果都遵守）

- 只用**验证集**按人平均 MAE（ppMAE）选型；测试集只对最终选中方案评估一次。
- 纯个人基线（r7/r14/r7s/r14s）只作为对照，**不能替换 ML 候选**：项目要求自建经典模型必须被智能体工具实际调用。
- GBDT/hybrid 需比 Ridge 好 >0.005 才替换 Ridge；hybrid 需比纯 GBDT 好 >0.001 才替换纯 GBDT。
- 冷启动：全局中位数是默认回退；上下文模型需在 history-masked 验证集上比全局中位数好 >0.01 才替换。
- 最终选中：睡眠 `GBDT(Huber 1.5, 3-seed) + 15% 个人14日中位数`；体力 `GBDT(Huber 1.5, 3-seed) + 15% 个人14日中位数`；认知 `GBDT(squared + recency 2.0, 3-seed)`；冷启动三个目标均回退全局中位数（4/3/3）。

## 5. 诚实结论（先看这里）

- **睡眠 known-user test 0.5603**：未达到 ≤0.522 的目标，也仍差于个人 7 日基线 0.5224；比上一版 GBDT 0.5626 略好。验证集上纯 r14（0.4338）最好，但按约束不能选纯基线；最终 hybrid 是验证集最好的 ML 候选（0.4877）。约束澄清前的纯 r14 诊断运行测试为 0.5525，也仍差于 0.5224。
- **冷启动 0.7791 / 0.5565 / 0.5518**：与全局中位数基线完全相等，达到“不差于全局中位数”的底线，但没有超过。
- **体力/认知**：known-user test 分别 0.5999 / 0.6615，均优于上一版和基线；with_history 0.5751 / 0.5420，均优于上一版。体力 with_history 仍弱于全局中位数 0.5565。
- 测试集很小（known-user 14 人、new-user 31 人）；0.01–0.02 的差异需谨慎解读。
- `web/`、`README.md`、`docs/` 中仍有 v1 的硬编码叙述，本次模型侧改动未修改它们；需要文档/前端同步。

## 6. 重新生成实验包

```powershell
& 'D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe' src\ml\experiment_report.py
```

该命令读取 `models/metrics.json`、`models/state_model.joblib`、`data/processed`、`models/experiments/hpo_search.json`、`models/experiments/historical.json`，重新生成 `experiments.json`、`experiments.csv`、`val_predictions.json`、`experiment_report.md`、`dashboard.html`。如果重新训练了最终模型，先跑 `scripts/train.py`，再跑本命令即可刷新面板。
