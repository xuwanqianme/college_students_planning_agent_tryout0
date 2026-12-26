"""JSONL logging for tool calls and guardrail/LLM events."""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from .guardrails import redact_pii

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG = ROOT / "logs" / "tool_calls.jsonl"
DEFAULT_EVENT_LOG = ROOT / "logs" / "events.jsonl"
SENSITIVE_KEY = re.compile(
    r"sleep_last|sleep_minutes|feedback|corrected|runtime_context|current_energy|heart|note|predicted_state", re.I
)


def _mask_value(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: "<redacted>" for k in v.keys()}
    if isinstance(v, list):
        return [f"<redacted:{len(v)} items>"]
    return "<redacted>"


def sanitize_args(obj: Any) -> Any:
    """Redact PII and mask sensitive health/feedback values while keeping keys."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if SENSITIVE_KEY.search(str(k)):
                out[k] = _mask_value(v)
            else:
                out[k] = sanitize_args(v)
        return out
    if isinstance(obj, list):
        return [sanitize_args(v) for v in obj]
    if isinstance(obj, str):
        v, _ = redact_pii(obj)
        return v
    return obj


def summarize_output(obj: Any, max_len: int = 600) -> str:
    if isinstance(obj, str):
        text = obj
    else:
        try:
            text = json.dumps(obj, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001
            text = str(obj)
    text, _ = redact_pii(text)
    if len(text) > max_len:
        text = text[:max_len] + "…"
    return text


class ToolLogger:
    def __init__(self, path: str | Path = DEFAULT_LOG, event_path: str | Path = DEFAULT_EVENT_LOG):
        self.path = Path(path)
        self.event_path = Path(event_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.event_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _append(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def log_tool_call(
        self,
        *,
        session_id: str,
        user_input: str,
        tool_name: str,
        arguments: dict[str, Any],
        output: Any,
        success: bool,
        latency_ms: float,
        error: str | None = None,
        step_index: int = 0,
        model_version: str | None = None,
        prompt_version: str | None = None,
        weather_source: str | None = None,
        attempt: int = 1,
        user_id: str | None = None,
        target_date: str | None = None,
    ) -> dict[str, Any]:
        clean_input, _ = redact_pii(user_input or "")
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "event_type": "tool_call",
            "session_id": session_id,
            "user_id": user_id,
            "user_input": clean_input,
            "tool_name": tool_name,
            "arguments": sanitize_args(arguments or {}),
            "output_summary": summarize_output(output),
            "success": bool(success),
            "latency_ms": round(float(latency_ms), 2),
            "error": error,
            "step_index": int(step_index),
            "attempt": int(attempt),
            "model_version": model_version,
            "prompt_version": prompt_version,
            "weather_source": weather_source,
            "target_date": target_date,
        }
        self._append(self.path, rec)
        return rec

    def log_event(
        self,
        *,
        event_type: str,
        session_id: str,
        user_input: str = "",
        detail: dict[str, Any] | None = None,
        success: bool = True,
    ) -> dict[str, Any]:
        clean_input, _ = redact_pii(user_input or "")
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "event_type": event_type,
            "session_id": session_id,
            "user_input": clean_input,
            "success": bool(success),
            "detail": sanitize_args(detail or {}),
        }
        self._append(self.event_path, rec)
        return rec

    def read_tool_logs(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except Exception:  # noqa: BLE001
                continue
        return out
