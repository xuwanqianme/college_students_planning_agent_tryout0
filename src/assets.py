"""Model / tool bundle discovery, download and safe extraction.

The repository ships the trained artifacts in ``models/`` and the processed
observation tables in ``data/processed/`` so that a plain ``git clone`` is
enough to run the agent.  This module adds an optional "lean clone" path:

* ``dist/state_model_v2_bundle.zip`` is a self-contained bundle containing
  model parameters, tool manifest, processed observations and simulated
  health-app records;
* ``scripts/export_release.py`` builds it;
* ``scripts/fetch_model.py``, ``start.py`` and the UI setup panel can download
  it from a GitHub Release (or a custom URL) when ``models/state_model.joblib``
  is missing.

No secret is ever stored in the bundle.  Downloaded archives are checked for
path traversal before extraction.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ["state_model.joblib", "model_card.json", "metrics.json"]
DATA_FILES = ["obs_surveys.csv", "obs_sleep.csv", "feature_schema.json"]
BUNDLE_VERSION = "state_model_v2"
DEFAULT_BUNDLE_FILE = "dist/state_model_v2_bundle.zip"
RELEASE_ASSET = "state_model_v2_bundle.zip"


def _cfg() -> dict[str, Any]:
    try:
        from src.config import load_config

        return load_config()
    except Exception:  # noqa: BLE001
        return {}


def bundle_status() -> dict[str, Any]:
    """Return non-secret status about model/data/tool availability."""
    model_missing = [f for f in MODEL_FILES if not (ROOT / "models" / f).exists()]
    data_missing = [f for f in DATA_FILES if not (ROOT / "data" / "processed" / f).exists()]
    virtual = ROOT / "data" / "virtual_health" / "health_records.csv"
    card: dict[str, Any] = {}
    try:
        card = json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    source = resolve_bundle_source()
    local_bundle = ROOT / DEFAULT_BUNDLE_FILE
    return {
        "model_ready": not model_missing,
        "data_ready": not data_missing,
        "virtual_health_ready": virtual.exists(),
        "model_version": card.get("version"),
        "model_missing": model_missing,
        "data_missing": data_missing,
        "model_path": "models/state_model.joblib",
        "bundle_file": str(local_bundle.relative_to(ROOT)) if local_bundle.exists() else None,
        "bundle_source": source,
        "bundle_version": BUNDLE_VERSION,
        "tools_manifest": (ROOT / "models" / "tool_manifest.json").exists(),
    }


def resolve_bundle_source(explicit: str | None = None) -> dict[str, Any] | None:
    """Resolve where a model bundle can be fetched from.

    Priority: explicit path/URL -> ``MODEL_BUNDLE_URL`` -> config
    ``assets.bundle_url`` -> local ``dist/state_model_v2_bundle.zip`` ->
    GitHub Release (``assets.github_repo`` / ``project.github_repo``).
    """
    if explicit:
        p = Path(explicit)
        if p.exists():
            return {"kind": "local", "path": str(p.resolve()), "label": f"local:{p.name}"}
        return {"kind": "url", "url": explicit, "label": explicit}

    cfg = _cfg()
    assets = cfg.get("assets") or {}
    env_url = os.environ.get("MODEL_BUNDLE_URL")
    if env_url:
        return {"kind": "url", "url": env_url, "label": "env:MODEL_BUNDLE_URL"}
    if assets.get("bundle_url"):
        return {"kind": "url", "url": str(assets["bundle_url"]), "label": "config:assets.bundle_url"}

    local_rel = assets.get("bundle_file") or DEFAULT_BUNDLE_FILE
    local = ROOT / str(local_rel)
    if local.exists():
        return {"kind": "local", "path": str(local.resolve()), "label": f"local:{local.name}"}

    repo = str(assets.get("github_repo") or (cfg.get("project") or {}).get("github_repo") or "").strip()
    if repo:
        url = f"https://github.com/{repo}/releases/latest/download/{RELEASE_ASSET}"
        proxy = str(os.environ.get("GH_PROXY") or assets.get("gh_proxy") or "").strip().rstrip("/")
        if proxy:
            url = f"{proxy}/{url}"
        return {"kind": "url", "url": url, "label": f"github-release:{repo}"}
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(zip_path: Path, dest: Path = ROOT) -> list[str]:
    """Extract a bundle after rejecting absolute paths and ``..`` traversal."""
    dest = dest.resolve()
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or name.startswith("../") or "/../" in name or name == "..":
                raise ValueError(f"unsafe path in bundle: {info.filename}")
            target = (dest / name).resolve()
            if dest != target and dest not in target.parents:
                raise ValueError(f"unsafe path in bundle: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(name)
    return extracted


def _download(url: str, timeout: int = 180) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="energy_bundle_"))
    target = tmp / RELEASE_ASSET
    req = urllib.request.Request(url, headers={"User-Agent": "energy-agent-course-project/2.0"})
    print(f"[assets] downloading {url} ...", flush=True)
    with urllib.request.urlopen(req, timeout=timeout) as resp, target.open("wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"[assets] downloaded {target.stat().st_size / 1024 / 1024:.2f} MB", flush=True)
    return target


def fetch_bundle(explicit: str | None = None, force: bool = False, quiet: bool = False) -> dict[str, Any]:
    """Fetch and extract the model/tool bundle if needed.

    Returns ``{ok, skipped, source, extracted_files, model_version, message}``.
    """
    status = bundle_status()
    if status["model_ready"] and status["data_ready"] and not force:
        return {
            "ok": True,
            "skipped": True,
            "source": status.get("bundle_source"),
            "model_version": status.get("model_version"),
            "message": "模型与数据已就绪，无需拉取。",
        }
    source = resolve_bundle_source(explicit)
    if source is None:
        return {
            "ok": False,
            "skipped": False,
            "error": "未找到模型包：请设置 MODEL_BUNDLE_URL、config.yaml assets.github_repo，或运行 scripts/export_release.py 生成本地 dist 包。",
        }
    tmp: Path | None = None
    try:
        if source["kind"] == "local":
            bundle = Path(source["path"])
            if not bundle.exists():
                return {"ok": False, "error": f"本地模型包不存在: {bundle}"}
        else:
            tmp = _download(source["url"])
            bundle = tmp / RELEASE_ASSET
        files = _safe_extract(bundle)
        if not quiet:
            print(f"[assets] extracted {len(files)} files from {source['label']}", flush=True)
        info = {
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source": source,
            "bundle_sha256": _sha256(bundle),
            "bundle_size": bundle.stat().st_size,
            "files": len(files),
        }
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "models" / ".bundle_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        st = bundle_status()
        if not st["model_ready"] or not st["data_ready"]:
            return {"ok": False, "error": "模型包已解压但模型/数据仍不完整，请检查 bundle 内容。", "status": st}
        return {
            "ok": True,
            "skipped": False,
            "source": source,
            "extracted_files": len(files),
            "model_version": st.get("model_version"),
            "message": f"已拉取模型与工具包（{source['label']}）。",
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
