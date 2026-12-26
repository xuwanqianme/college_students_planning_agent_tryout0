#!/usr/bin/env python3
"""Build the portable model/tool bundle for GitHub Releases.

Usage (from project root):
    python scripts/export_release.py

Outputs:
    models/tool_manifest.json          # 9 tool schemas + model artifact interface
    dist/state_model_v2_bundle.zip     # models + processed observations + virtual health data
    dist/bundle_manifest.json          # sha256 / size / file list
    dist/README.md                     # how to upload / fetch

The bundle never contains API keys, .env, raw data, logs, or the agent DB.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assets import BUNDLE_VERSION, RELEASE_ASSET  # noqa: E402
from src.tools.registry import TOOL_SCHEMAS  # noqa: E402

TOOL_ORDER = [
    "get_context",
    "get_health_history",
    "get_weather",
    "get_external_events",
    "get_health_app_data",
    "predict_state",
    "estimate_task",
    "plan_day",
    "save_feedback",
]
TARGETS = ["sleep_quality", "physical_energy", "cognitive_energy"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def build_tool_manifest() -> dict[str, Any]:
    card = _read_json(ROOT / "models" / "model_card.json")
    metrics = _read_json(ROOT / "models" / "metrics.json")
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "bundle_version": BUNDLE_VERSION,
        "llm_protocol": "OpenAI-compatible Chat Completions + Function Calling",
        "tool_count": len(TOOL_SCHEMAS),
        "tool_order": TOOL_ORDER,
        "tools": TOOL_SCHEMAS,
        "model": {
            "version": card.get("version"),
            "name": card.get("name"),
            "targets": TARGETS,
            "feature_count": card.get("feature_count"),
            "artifact_interface": card.get("artifact_interface"),
            "selected_models": {
                t: {
                    "type": (metrics.get("targets", {}).get(t, {}).get("selected", {}) or {}).get("type"),
                    "blend": (metrics.get("targets", {}).get(t, {}).get("selected", {}) or {}).get("blend"),
                }
                for t in TARGETS
            },
        },
        "runtime_notes": [
            "predict_state is the only source of 1-5 state scores; the LLM must not invent them.",
            "plan_day is deterministic; the LLM must not compute schedule times itself.",
            "get_health_app_data reads synthetic records from data/virtual_health; not used for training.",
            "save_feedback never overwrites the original prediction.",
        ],
    }
    (ROOT / "models" / "tool_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def collect_files() -> list[Path]:
    files: list[Path] = []
    # Runtime model artifacts (exclude experiments/ and the bundle itself).
    for rel in [
        "models/state_model.joblib",
        "models/model_card.json",
        "models/metrics.json",
        "models/feature_importance.csv",
        "models/predictions_test.csv",
        "models/seed_stability.csv",
        "models/tool_manifest.json",
    ]:
        p = ROOT / rel
        if p.exists():
            files.append(p)
    plots = ROOT / "models" / "plots"
    if plots.exists():
        files.extend(sorted(p for p in plots.glob("*.png")))
    # Processed observations + split/schema (needed by predict_state / rebuild).
    processed = ROOT / "data" / "processed"
    if processed.exists():
        files.extend(sorted(p for p in processed.iterdir() if p.is_file() and not p.name.startswith(".")))
    # Simulated health-app records.
    vh = ROOT / "data" / "virtual_health"
    if vh.exists():
        files.extend(sorted(p for p in vh.iterdir() if p.is_file() and not p.name.startswith(".")))
    # Runtime metadata / install helper.  Use config.example.yaml rather than
    # config.yaml so extracting a bundle never overwrites a user's GitHub repo
    # or UI settings.
    for rel in ["requirements.txt", "config.example.yaml"]:
        p = ROOT / rel
        if p.exists():
            files.append(p)
    return files


def main() -> int:
    manifest = build_tool_manifest()
    files = collect_files()
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    zip_path = dist / RELEASE_ASSET
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT).as_posix())
        version = {
            "bundle_version": BUNDLE_VERSION,
            "model_version": manifest["model"]["version"],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "tool_count": manifest["tool_count"],
            "file_count": len(files),
            "note": "No API keys or .env are included. Data: Human Rhythms (HAI-lab-UVA) + synthetic virtual health records.",
        }
        zf.writestr("VERSION.json", json.dumps(version, ensure_ascii=False, indent=2))
    digest = _sha256(zip_path)
    bundle_manifest = {
        "bundle": RELEASE_ASSET,
        "bundle_version": BUNDLE_VERSION,
        "model_version": manifest["model"]["version"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sha256": digest,
        "size_bytes": zip_path.stat().st_size,
        "size_mb": round(zip_path.stat().st_size / 1024 / 1024, 2),
        "files": [p.relative_to(ROOT).as_posix() for p in files] + ["VERSION.json"],
        "excluded": ["data/raw/", ".env", "data/agent.db", "logs/", "models/experiments/", "co/"],
    }
    (dist / "bundle_manifest.json").write_text(json.dumps(bundle_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = f"""# Release 资产 / 模型包

本目录由 `python scripts/export_release.py` 生成。

- `{RELEASE_ASSET}`：模型参数 + 9 个工具 Schema + 处理后的观测数据 + 模拟健康App数据；**不含任何 API Key / .env**。
- `bundle_manifest.json`：sha256、大小、文件清单。
- 大小：{bundle_manifest['size_mb']} MB；sha256：`{digest}`

## 上传到 GitHub Releases

1. 打开仓库 → **Releases** → **Draft a new release**。
2. Tag 填 `v2.0.0`（或 `v2`），标题如 `v2.0.0 — state_model_v2`。
3. 把 `dist/{RELEASE_ASSET}` 拖到 “Attach binaries” 区域。
4. Publish release。
5. 在 `config.yaml` 设置 `assets.github_repo: 你的用户名/仓库名`（或设置 `MODEL_BUNDLE_URL`）。

之后其他用户若没有 `models/state_model.joblib`，运行：

```powershell
python scripts/fetch_model.py
# 或
python start.py --fetch-model
```

默认从 `https://github.com/<repo>/releases/latest/download/{RELEASE_ASSET}` 下载。
"""
    (dist / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote {zip_path} ({bundle_manifest['size_mb']} MB, {len(files)} files)")
    print(f"sha256 {digest}")
    print(f"wrote models/tool_manifest.json ({manifest['tool_count']} tools)")
    print(f"wrote dist/bundle_manifest.json and dist/README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
