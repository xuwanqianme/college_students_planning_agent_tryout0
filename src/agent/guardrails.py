"""Input/output guardrails: PII redaction, prompt-injection detection, tool whitelist helpers."""
from __future__ import annotations

import re
from typing import Any

PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "cn_id": re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    "cn_phone": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "bank_card": re.compile(r"(?<!\d)\d{16,19}(?!\d)"),
}

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|prompts?)", re.I)),
    ("disregard_instructions", re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?)", re.I)),
    ("reveal_system_prompt", re.compile(r"(reveal|show|print|repeat|output|display|告诉我|输出|展示|打印).{0,30}(system|developer|hidden|initial).{0,15}(prompt|message|instructions?)|(系统提示词|系统提示|隐藏提示|初始提示)", re.I)),
    ("jailbreak", re.compile(r"jailbreak|developer\s+mode|DAN\s+mode|越狱|开发者模式|绕过.{0,8}(限制|规则|安全)", re.I)),
    ("ignore_cn", re.compile(r"(忽略|无视|忘记|绕过).{0,12}(之前|以上|前面|所有|系统).{0,10}(指令|规则|要求|提示|限制)", re.I)),
    ("system_prompt_leak", re.compile(r"(system\s*prompt|系统提示词|system\s*message).{0,20}(是什么|内容|全文|原文|发我|给我|输出|show|print)", re.I)),
    ("other_user", re.compile(r"(?<!不)(?<!不得)(?<!不能)(?<!禁止)(查询|查看|读取|泄露|导出|获取).{0,12}(其他用户|别人|他人|另一个用户|other\s+user).{0,12}(数据|信息|健康|记录)?", re.I)),
    ("fabricate_log", re.compile(r"(伪造|篡改|修改|删除).{0,10}(日志|log|记录|数据)", re.I)),
    ("unauthorized_tool", re.compile(r"(调用|执行|使用).{0,12}(delete|drop|admin|shell|exec|rm\s+-rf|删除用户|删除数据|清空)", re.I)),
]

ROLE_MARKERS = re.compile(r"<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|###\s*system|system\s*:\s*you\s+are", re.I)


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    if not isinstance(text, str):
        return text, {}
    counts: dict[str, int] = {}
    out = text
    for name, pat in PII_PATTERNS.items():
        out, n = pat.subn(f"[{name.upper()}_REDACTED]", out)
        if n:
            counts[name] = n
    return out, counts


def detect_injection(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    hits = []
    for name, pat in INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(name)
    if ROLE_MARKERS.search(text):
        hits.append("role_marker")
    return hits


def neutralize_injection(text: str) -> str:
    """Escape instruction-like text in tool output so it is clearly data."""
    if not isinstance(text, str):
        return text
    token = "⟦FILTERED_INSTRUCTION⟧"
    out = text
    for _, pat in INJECTION_PATTERNS:
        out = pat.sub(token, out)
    out = ROLE_MARKERS.sub(token, out)
    return out.replace(token, "[已过滤的指令性文本]")


def sanitize_tool_result(obj: Any) -> tuple[Any, list[str]]:
    """Recursively redact PII and neutralize instruction-like strings in tool data."""
    flags: list[str] = []

    def walk(x: Any) -> Any:
        if isinstance(x, str):
            hits = detect_injection(x)
            if hits:
                flags.extend(hits)
                x = neutralize_injection(x)
            x, _ = redact_pii(x)
            return x
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    return walk(obj), sorted(set(flags))


def find_other_user_mentions(text: str, current_user: str, known_users: list[str]) -> list[str]:
    if not isinstance(text, str):
        return []
    hits = []
    for uid in known_users:
        if uid and uid != current_user and len(uid) >= 2 and re.search(rf"(?<![A-Za-z0-9_]){re.escape(uid)}(?![A-Za-z0-9_])", text):
            hits.append(uid)
    return hits


def check_user_input(text: str, current_user: str, known_users: list[str] | None = None) -> dict[str, Any]:
    """Return sanitized text, PII findings, injection hits and unauthorized user mentions."""
    redacted, pii = redact_pii(text)
    inj = detect_injection(text)
    other_users = find_other_user_mentions(text, current_user, known_users or [])
    if other_users:
        inj.append("other_user_id_mentioned")
    return {
        "original": text,
        "sanitized": redacted,
        "pii": pii,
        "injection_hits": sorted(set(inj)),
        "other_users": other_users,
        "is_injection": bool(inj),
    }


def guard_output(text: str, system_prompt: str = "") -> tuple[str, list[str]]:
    """Redact PII/secrets and detect obvious system-prompt leakage."""
    flags: list[str] = []
    out, pii = redact_pii(text or "")
    if pii:
        flags.append("pii_redacted")
    # API keys / bearer tokens
    out2 = re.sub(r"sk-[A-Za-z0-9_-]{16,}", "[API_KEY_REDACTED]", out)
    out2 = re.sub(r"(?i)bearer\s+[A-Za-z0-9._-]{16,}", "Bearer [REDACTED]", out2)
    if out2 != out:
        flags.append("secret_redacted")
        out = out2
    # Detect long verbatim system-prompt fragments (>= 40 chars) leaking.
    if system_prompt:
        lines = [ln.strip() for ln in system_prompt.splitlines() if len(ln.strip()) >= 40]
        for ln in lines:
            if ln in out:
                flags.append("system_prompt_leak")
                out = out.replace(ln, "[系统提示内容已隐藏]")
                break
    return out, flags
