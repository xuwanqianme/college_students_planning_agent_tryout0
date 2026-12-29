"""Safe local API configuration for the web setup panel and ``start.py``.

Keys are written only to the project's gitignored ``.env`` and are never
returned to the browser or printed.  The UI only receives masked status.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from .llm import ROOT, _mask, load_dotenv, normalize_api_key, validate_api_key

ENV_PATH = ROOT / ".env"

PROVIDER_PRESETS: list[dict[str, Any]] = [
    {
        "id": "auto",
        "label": "自动检测主机 API（推荐）",
        "needs_key": False,
        "base_url": "",
        "model": "",
        "note": "检查环境变量 / .env / DSH 本机凭据；DEEPSEEK_API_KEY 无效时会继续尝试其他有效主机网关；都没有则用 MockLLM。",
    },
    {
        "id": "deepseek",
        "label": "DeepSeek 官方 API",
        "needs_key": True,
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "note": "需要有效的 DeepSeek API Key；本机环境里的 DEEPSEEK_API_KEY 目前返回 401，请换有效 key。",
    },
    {
        "id": "tongji",
        "label": "同济 AI 网关（DeepSeek-V4.1-Flash）",
        "needs_key": True,
        "base_url": "https://agi.tongji.edu.cn/v1",
        "model": "DeepSeek-V4.1-Flash",
        "note": "需要网关 API Key；如果本机 DSH 凭据已配置，可用“自动检测”直接复用。",
    },
    {
        "id": "openai",
        "label": "OpenAI 兼容接口（OpenAI 官方）",
        "needs_key": True,
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "note": "需要 OpenAI API Key；也可改用其他 OpenAI-compatible 网关。",
    },
    {
        "id": "custom",
        "label": "自定义 OpenAI-compatible 接口",
        "needs_key": True,
        "base_url": "",
        "model": "",
        "note": "填写 base_url（通常以 /v1 结尾）、模型名和 API Key；会用 GET /models 验证。",
    },
    {
        "id": "mock",
        "label": "MockLLM（离线演示，不调用外部 API）",
        "needs_key": False,
        "base_url": "",
        "model": "",
        "note": "确定性规则策略，走同一套工具协议；用于离线演示或没有可用 Key 时。",
    },
]


def get_provider_presets() -> list[dict[str, Any]]:
    return [dict(p) for p in PROVIDER_PRESETS]


def _parse_env_file(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def _format_value(value: str) -> str:
    if value == "" or any(ch in value for ch in ' #"\''):
        return '"' + value.replace('"', '\\"') + '"'
    return value


def write_env_updates(updates: dict[str, str | None], path: Path | None = None) -> Path:
    """Merge KEY=VALUE updates into ``.env``.

    ``None`` removes the key.  Existing comments and unrelated keys are kept.
    The returned path is the written file.  No value is logged.
    """
    p = Path(path) if path else ENV_PATH
    lines = _parse_env_file(p)
    remaining = dict(updates)
    out: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key.startswith("export "):
                key = key[len("export ") :].strip()
            if key in remaining:
                val = remaining.pop(key)
                if val is not None:
                    out.append(f"{key}={_format_value(str(val))}")
                continue
        out.append(raw)
    for key, val in remaining.items():
        if val is not None:
            out.append(f"{key}={_format_value(str(val))}")
    p.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except Exception:  # noqa: BLE001
        pass
    return p


def _apply_env(updates: dict[str, str | None]) -> None:
    for key, val in updates.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(val)


def configure_llm(
    provider: str = "auto",
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    timeout: int = 15,
) -> dict[str, Any]:
    """Validate and persist an LLM provider choice; never returns the key."""
    load_dotenv()
    pid = (provider or "auto").strip().lower()
    presets = {p["id"]: p for p in PROVIDER_PRESETS}
    if pid not in presets:
        return {"ok": False, "error": f"未知 provider: {provider}"}
    preset = presets[pid]

    if pid == "mock":
        updates: dict[str, str | None] = {"LLM_PROVIDER": "mock"}
        write_env_updates(updates)
        _apply_env(updates)
        return {"ok": True, "provider": "mock", "message": "已切换为 MockLLM（离线演示）。"}

    if pid == "auto":
        updates = {"LLM_PROVIDER": "auto", "LLM_API_KEY": None, "LLM_BASE_URL": None, "LLM_MODEL": None}
        write_env_updates(updates)
        _apply_env(updates)
        return {
            "ok": True,
            "provider": "auto",
            "message": "已恢复自动检测；将使用主机上第一个有效 API，否则回退 MockLLM。",
        }

    key = normalize_api_key(api_key)
    base = (base_url or preset.get("base_url") or "").strip().rstrip("/")
    mdl = (model or preset.get("model") or "").strip()
    if not key:
        return {"ok": False, "error": "该 provider 需要 API Key；请填写，或改用“自动检测主机 API”。"}
    if not base or not mdl:
        return {"ok": False, "error": "该 provider 需要 base_url 和 model。"}
    if not base.startswith(("http://", "https://")):
        return {"ok": False, "error": "base_url 必须以 http:// 或 https:// 开头。"}
    valid, detail = validate_api_key(base, key, timeout=timeout)
    if not valid:
        return {"ok": False, "error": f"API Key 验证失败（未保存）：{detail}"}

    updates = {
        "LLM_PROVIDER": "auto",
        "LLM_API_KEY": key,
        "LLM_BASE_URL": base,
        "LLM_MODEL": mdl,
    }
    write_env_updates(updates)
    _apply_env(updates)
    return {
        "ok": True,
        "provider": pid,
        "message": f"已保存并验证 {preset['label']}；重启后仍生效（写入 .env，gitignored）。",
    }


def env_summary() -> dict[str, Any]:
    """Non-secret view of the local .env configuration."""
    load_dotenv()
    key = normalize_api_key(os.environ.get("LLM_API_KEY") or "")
    return {
        "env_file": str(ENV_PATH),
        "env_exists": ENV_PATH.exists(),
        "provider": os.environ.get("LLM_PROVIDER") or "auto",
        "base_url": os.environ.get("LLM_BASE_URL") or "",
        "model": os.environ.get("LLM_MODEL") or "",
        "api_key_masked": _mask(key) if key else None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z") if ENV_PATH.exists() else None,
    }
