# 新实验输出目录（runs/）

`scripts/train.py` 在 `--validation-only`、`--name` 或 `--config` 指定 `output_dir` 时，默认把产物写到本目录下的 `<name>/`：

```
models/experiments/runs/<name>/
  state_model.joblib
  metrics.json
  model_card.json
  feature_importance.csv
  seed_stability.csv
  predictions_test.csv   # 仅完整测试评估（未勾选 validation_only）时生成
```

推荐流程：

1. 在 `dashboard.html` 的“调整训练”区域勾选 `validation_only`，生成配置和 PowerShell 命令；
2. 运行命令（只评估验证集，不碰测试集）；
3. 把该 run 的 `metrics.json` 拖进面板“加载新 run 的 metrics.json 做对比”区域，比较验证 ppMAE；
4. 确认方案后，取消 `validation_only` 再跑一次完整评估（测试集只评估一次），并更新 `models/`（或把该 run 作为新的候选）。

`--validation-only` 且未给 `--output-dir` 时，默认不会覆盖最终 `models/`；最终 `models/` 只应由确认后的完整运行更新。
