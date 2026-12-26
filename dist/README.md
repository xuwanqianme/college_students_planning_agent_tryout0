# Release 资产 / 模型包

本目录由 `python scripts/export_release.py` 生成。

- `state_model_v2_bundle.zip`：模型参数 + 9 个工具 Schema + 处理后的观测数据 + 模拟健康App数据；**不含任何 API Key / .env**。
- `bundle_manifest.json`：sha256、大小、文件清单。
- 大小：7.24 MB；sha256：`c4d6d6c6c5df445d0c907da0d23fec31e231d50bebc632670c5fd8a8e823bc36`

## 上传到 GitHub Releases

1. 打开仓库 → **Releases** → **Draft a new release**。
2. Tag 填 `v2.0.0`（或 `v2`），标题如 `v2.0.0 — state_model_v2`。
3. 把 `dist/state_model_v2_bundle.zip` 拖到 “Attach binaries” 区域。
4. Publish release。
5. 在 `config.yaml` 设置 `assets.github_repo: 你的用户名/仓库名`（或设置 `MODEL_BUNDLE_URL`）。

之后其他用户若没有 `models/state_model.joblib`，运行：

```powershell
python scripts/fetch_model.py
# 或
python start.py --fetch-model
```

默认从 `https://github.com/<repo>/releases/latest/download/state_model_v2_bundle.zip` 下载。
