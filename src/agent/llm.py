"""LLM interface: host-API auto-detection, OpenAI-compatible function calling, Mock fallback.

The project never stores an API key in source code.  At startup it checks:
  1) project `.env` (gitignored) and process environment variables;
  2) optional DSH host credentials (`~/.dsh/.credentials.yaml`, `refs.TONGJI_AI_API_KEY`);
and validates each candidate against `{base_url}/models`.  The first valid key
is used; if none is valid, the deterministic MockLLM is used (same tool protocol).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] | None = None
    mode: str = "mock"


class LLMError(Exception):
    pass


class OpenAICompatibleLLM:
    """Minimal OpenAI-compatible chat client using urllib (no SDK dependency)."""

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.2, timeout: int = 60, max_tokens: int = 1200, mode: str = "openai"):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.mode = mode

    def _to_openai_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            role = m.get("role")
            if role == "assistant" and m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", "{}")
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    tcs.append(
                        {
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {"name": fn.get("name", ""), "arguments": args},
                        }
                    )
                out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
            elif role == "tool":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id", ""),
                        "name": m.get("name", ""),
                        "content": m.get("content", ""),
                    }
                )
            else:
                out.append({"role": role, "content": m.get("content", "")})
        return out

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        url = self.base_url + "/chat/completions"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._to_openai_messages(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "energy-agent-course-project/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8")[:500]
            except Exception:  # noqa: BLE001
                pass
            raise LLMError(f"LLM HTTP {exc.code}: {detail}")
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"LLM request failed: {type(exc).__name__}: {exc}")
        try:
            msg = raw["choices"][0]["message"]
        except Exception:  # noqa: BLE001
            raise LLMError(f"Unexpected LLM response: {str(raw)[:300]}")
        tool_calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            args_raw = fn.get("arguments", "{}")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                if not isinstance(args, dict):
                    args = {}
            except Exception:  # noqa: BLE001
                args = {}
            tool_calls.append(
                {
                    "id": tc.get("id") or f"call_{int(time.time()*1000)}_{i}",
                    "name": fn.get("name", ""),
                    "arguments": args,
                }
            )
        content = msg.get("content") or ""
        # Reasoning models may return `content: null` when max_tokens is too
        # small; expose a clear error instead of silently returning an empty
        # answer (tool-call turns legitimately have empty content).
        if not content and not tool_calls and msg.get("reasoning"):
            raise LLMError("LLM returned reasoning only (content=null); increase max_tokens or reduce prompt length.")
        return LLMResponse(content=content, tool_calls=tool_calls, raw=raw, mode=self.mode)


# ---------------------------------------------------------------------------
# Host API discovery / validation
# ---------------------------------------------------------------------------
# Provider defaults by environment/credential name.  Explicit LLM_BASE_URL /
# LLM_MODEL always win.
PROVIDER_DEFAULTS: dict[str, tuple[str, str]] = {
    "LLM_API_KEY": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "DEEPSEEK_API_KEY": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "TONGJI_AI_API_KEY": ("https://agi.tongji.edu.cn/v1", "DeepSeek-V4.1-Flash"),
    "OPENAI_API_KEY": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "QWEN_API_KEY": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    "DASHSCOPE_API_KEY": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
}
KEY_ORDER = ["LLM_API_KEY", "DEEPSEEK_API_KEY", "TONGJI_AI_API_KEY", "OPENAI_API_KEY", "QWEN_API_KEY", "DASHSCOPE_API_KEY"]


def load_dotenv(path: str | Path | None = None) -> None:
    """Load simple KEY=VALUE lines from project `.env` into os.environ (no override)."""
    p = Path(path) if path else ROOT / ".env"
    if not p.exists():
        return
    try:
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :]
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v
    except Exception:  # noqa: BLE001
        pass


def _dsh_credentials_path() -> Path:
    return Path.home() / ".dsh" / ".credentials.yaml"


def normalize_api_key(value: str | None) -> str:
    """Trim whitespace and accidental surrounding quotes from an API key.

    Windows users sometimes store env vars as ``"sk-..."`` (the quotes become
    part of the value, e.g. via a nested ``setx`` / registry write).  Sending
    those quotes as part of the Bearer token causes HTTP 401, while the key
    itself is valid.  API keys never intentionally start/end with quotes.
    """
    return (value or "").strip().strip('"').strip("'").strip()


def _read_windows_env(name: str) -> str | None:
    """Read a persisted Windows env var (user or machine) even if this process predates it.

    User-level values are checked first: this matches Windows' own precedence
    (user env overrides machine env for new processes) and lets a user fix a
    broken machine-level value without administrator rights.
    """
    if os.name != "nt":
        return None
    try:
        import winreg  # type: ignore

        locations = [
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        ]
        for root, path in locations:
            try:
                with winreg.OpenKey(root, path) as k:
                    val, _ = winreg.QueryValueEx(k, name)
                    if val and str(val).strip():
                        return normalize_api_key(str(val))
            except OSError:
                continue
    except Exception:  # noqa: BLE001
        return None
    return None


def _read_dsh_refs() -> dict[str, str]:
    """Read DSH's local credential refs (only if present). Values are never logged."""
    p = _dsh_credentials_path()
    if not p.exists():
        return {}
    try:
        import yaml  # PyYAML is in requirements

        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        refs = data.get("refs") or {}
        return {str(k): str(v) for k, v in refs.items() if v}
    except Exception:  # noqa: BLE001
        return {}


def _mask(key: str) -> str:
    if not key:
        return "<missing>"
    return f"***{key[-4:]}" if len(key) > 4 else "***"


def validate_api_key(base_url: str, api_key: str, timeout: int = 15) -> tuple[bool, str]:
    """Validate a key with GET /models; fall back to a tiny chat if /models is 404."""
    api_key = normalize_api_key(api_key)
    if not api_key:
        return False, "empty API key"
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}", "User-Agent": "energy-agent-course-project/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return True, "models 200"
            return False, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            # Some gateways do not expose /models; test a minimal completion.
            try:
                body = {"model": "", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1, "temperature": 0}
                req2 = urllib.request.Request(
                    base_url.rstrip("/") + "/chat/completions",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": "energy-agent-course-project/1.0"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                    return (resp2.status == 200), f"chat {resp2.status}"
            except Exception as exc2:  # noqa: BLE001
                return False, f"HTTP 404 then {type(exc2).__name__}"
        return False, f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:120]}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:120]}"


def discover_host_apis(cfg: dict[str, Any] | None = None, include_dsh: bool = True, timeout: int = 15) -> list[dict[str, Any]]:
    """Inspect env/.env/DSH credentials and validate each candidate key.

    Returns records with key masked, source, base_url, model, valid, detail.
    """
    cfg = cfg or {}
    load_dotenv()
    env_keys: dict[str, str] = {}
    sources: dict[str, str] = {}
    for name in KEY_ORDER:
        val = normalize_api_key(os.environ.get(name))
        if not val:
            val = _read_windows_env(name)
            if val:
                sources[name] = "windows-env"
        else:
            sources[name] = "environment"
        if val:
            env_keys[name] = val
    dsh_refs = _read_dsh_refs() if include_dsh else {}
    # Add DSH keys that are not already found.
    for name, val in dsh_refs.items():
        val = normalize_api_key(val)
        if name in KEY_ORDER and val and name not in env_keys:
            env_keys[name] = val
            sources[name] = "dsh-credentials"

    # Explicit env overrides win; otherwise each provider uses its own default
    # (config.yaml's base_url/model are only a documentation default for DeepSeek).
    override_base = os.environ.get("LLM_BASE_URL")
    override_model = os.environ.get("LLM_MODEL")
    results: list[dict[str, Any]] = []
    for name in KEY_ORDER:
        key = env_keys.get(name)
        if not key:
            continue
        base, model = PROVIDER_DEFAULTS[name]
        if override_base:
            base = override_base
        if override_model:
            model = override_model
        source = sources.get(name, "environment")
        valid, detail = validate_api_key(base, key, timeout=timeout)
        results.append(
            {
                "name": name,
                "masked": _mask(key),
                "source": source,
                "base_url": base,
                "model": model,
                "valid": bool(valid),
                "detail": detail,
            }
        )
    return results


def build_llm(cfg: dict[str, Any] | None = None, force_mock: bool = False, validate: bool = True) -> Any:
    """Build a real LLM when a valid host key is found, otherwise MockLLM.

    Environment overrides:
      LLM_PROVIDER=mock|auto|openai|deepseek|qwen
      LLM_API_KEY / DEEPSEEK_API_KEY / TONGJI_AI_API_KEY / OPENAI_API_KEY / QWEN_API_KEY
      LLM_BASE_URL, LLM_MODEL, LLM_TEMPERATURE, LLM_TIMEOUT
    """
    cfg = cfg or {}
    load_dotenv()
    provider = (os.environ.get("LLM_PROVIDER") or cfg.get("provider") or "auto").lower()
    if force_mock or provider == "mock":
        from .mock_llm import MockLLM

        return MockLLM()

    timeout = int(os.environ.get("LLM_TIMEOUT") or cfg.get("timeout_sec", 60))
    max_tokens = int(cfg.get("max_tokens", 1600))
    candidates = discover_host_apis(
        cfg,
        include_dsh=bool(cfg.get("use_dsh_credentials", True)),
        timeout=int(cfg.get("validate_timeout_sec", 15)),
    )
    if validate:
        valid = [c for c in candidates if c["valid"]]
        if valid:
            chosen = valid[0]
            return OpenAICompatibleLLM(
                base_url=chosen["base_url"],
                api_key=_resolve_key_for(chosen["name"]),
                model=chosen["model"],
                temperature=float(os.environ.get("LLM_TEMPERATURE") or cfg.get("temperature", 0.2)),
                timeout=timeout,
                max_tokens=max_tokens,
                mode=f"openai:{chosen['model']}",
            )
        # No valid key: fall back to MockLLM. Log the failed candidates (masked).
        for c in candidates:
            print(f"[llm] candidate {c['name']} ({c['source']}, {c['masked']}) invalid: {c['detail']}", flush=True)
    else:
        # Validation disabled: use first available key without network check.
        if candidates:
            chosen = candidates[0]
            return OpenAICompatibleLLM(
                base_url=chosen["base_url"],
                api_key=_resolve_key_for(chosen["name"]),
                model=chosen["model"],
                temperature=float(os.environ.get("LLM_TEMPERATURE") or cfg.get("temperature", 0.2)),
                timeout=timeout,
                max_tokens=max_tokens,
                mode=f"openai:{chosen['model']}",
            )
    from .mock_llm import MockLLM

    return MockLLM()


def _resolve_key_for(name: str) -> str:
    """Resolve a key name from env, Windows persisted env, .env, or DSH credentials (never logged)."""
    val = normalize_api_key(os.environ.get(name)) or _read_windows_env(name)
    if val:
        return val
    refs = _read_dsh_refs()
    return normalize_api_key(refs.get(name, ""))


def describe_llm(llm: Any) -> dict[str, Any]:
    """Safe metadata for UI/health endpoints (no secrets)."""
    mode = getattr(llm, "mode", "unknown")
    out: dict[str, Any] = {"mode": mode, "model": getattr(llm, "model", None), "base_url": getattr(llm, "base_url", None)}
    out["is_mock"] = isinstance(llm, MockLLM_TYPE) if "MockLLM_TYPE" in globals() else mode == "mock"
    return out


# Late import for isinstance in describe_llm (avoids circular import at module load).
try:  # noqa: SIM105
    from .mock_llm import MockLLM as MockLLM_TYPE
except Exception:  # noqa: BLE001
    MockLLM_TYPE = ()  # type: ignore
