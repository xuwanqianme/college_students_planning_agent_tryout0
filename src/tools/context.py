"""Tool execution context and context/history tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from .errors import ToolError, ValidationError


@dataclass
class ToolContext:
    session_id: str
    user_id: str
    user_input: str
    current_date: str
    target_date: str
    city: str = "Charlottesville"
    timezone: str = "America/New_York"
    preferences: dict[str, Any] = field(default_factory=dict)
    wake_time: str = "07:30"
    bedtime: str = "23:30"
    available_slots: list[dict[str, str]] = field(default_factory=list)
    fixed_events: list[dict[str, Any]] = field(default_factory=list)
    tasks: list[dict[str, Any]] = field(default_factory=list)
    sleep_minutes: float | None = None
    current_energy: str | None = None
    memory: dict[str, Any] = field(default_factory=dict)
    last_prediction: dict[str, Any] | None = None
    last_plan: dict[str, Any] | None = None
    last_weather: dict[str, Any] | None = None
    last_events: dict[str, Any] | None = None
    health_app_record: dict[str, Any] | None = None
    health_source: str = "dataset"
    manual_health: dict[str, Any] = field(default_factory=dict)
    estimated_tasks: list[dict[str, Any]] = field(default_factory=list)
    known_users: list[str] = field(default_factory=list)
    step: int = 0
    tool_outputs: dict[str, Any] = field(default_factory=dict)


def get_context(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    missing = []
    if not ctx.tasks:
        missing.append("tasks")
    if not ctx.wake_time:
        missing.append("wake_time")
    if not ctx.bedtime:
        missing.append("bedtime")
    if ctx.sleep_minutes is None:
        missing.append("sleep_last_night_minutes(optional)")
    return {
        "user_id": ctx.user_id,
        "current_date": ctx.current_date,
        "target_date": ctx.target_date,
        "city": ctx.city,
        "timezone": ctx.timezone,
        "preferences": ctx.preferences,
        "wake_time": ctx.wake_time,
        "bedtime": ctx.bedtime,
        "available_slots": ctx.available_slots,
        "fixed_events": ctx.fixed_events,
        "tasks": ctx.tasks,
        "current_energy": ctx.current_energy,
        "sleep_last_night_minutes": ctx.sleep_minutes,
        "health_source": ctx.health_source,
        "manual_health": ctx.manual_health,
        "health_app_record": ctx.health_app_record,
        "last_prediction_id": (ctx.last_prediction or {}).get("prediction_id"),
        "missing_items": missing,
        "note": "仅读取当前授权用户的会话上下文；不访问其他用户数据，不读取未来数据。",
    }


def _records_for_history(obs: dict[str, Any], pid: str, target: date, days: int) -> list[dict[str, Any]]:
    surveys = obs["surveys"]
    sleep = obs["sleep"]
    steps = obs["steps"]
    hr = obs["heart_rate"]
    start = target - timedelta(days=days)
    dates = [start + timedelta(days=i) for i in range(days)]
    s = surveys[(surveys["pid"] == pid) & (surveys["target_date"] >= pd.Timestamp(start)) & (surveys["target_date"] < pd.Timestamp(target))]
    sl = sleep[(sleep["pid"] == pid) & (sleep["sleep_date"] >= pd.Timestamp(start)) & (sleep["sleep_date"] < pd.Timestamp(target))]
    st = steps[(steps["pid"] == pid) & (steps["date"] >= pd.Timestamp(start)) & (steps["date"] < pd.Timestamp(target))] if len(steps) else steps
    h = hr[(hr["pid"] == pid) & (hr["date"] >= pd.Timestamp(start)) & (hr["date"] < pd.Timestamp(target))]
    s = s.drop_duplicates("target_date").set_index("target_date")
    sl = sl.drop_duplicates("sleep_date").set_index("sleep_date")
    st = st.drop_duplicates("date").set_index("date") if len(st) else st
    h = h.drop_duplicates("date").set_index("date")
    out = []
    for d in dates:
        ts = pd.Timestamp(d)
        rec: dict[str, Any] = {"date": d.isoformat()}
        if ts in s.index:
            r = s.loc[ts]
            rec["survey"] = {
                "sleep_quality": _num(r.get("sleep_quality")),
                "cognitive_energy": _num(r.get("cognitive_energy")),
                "physical_energy": _num(r.get("physical_energy")),
                "emotional_energy": _num(r.get("emotional_energy")),
                "q7_mental_demand": _num(r.get("q7_mental_demand")),
                "q8_physical_demand": _num(r.get("q8_physical_demand")),
                "q9_pace": _num(r.get("q9_pace")),
            }
        if ts in sl.index:
            r = sl.loc[ts]
            rec["sleep"] = {
                "minutes_asleep": _num(r.get("minutes_asleep")),
                "efficiency": _num(r.get("efficiency")),
                "minutes_in_bed": _num(r.get("minutes_in_bed")),
                "available_at_0900": bool(r.get("sleep_available_at_0900")) if r.get("sleep_available_at_0900") == r.get("sleep_available_at_0900") else None,
            }
        if len(st) and ts in st.index:
            r = st.loc[ts]
            rec["steps"] = {"total": _num(r.get("steps_total")), "until_09": _num(r.get("steps_until_09"))}
        if ts in h.index:
            r = h.loc[ts]
            rec["resting_hr"] = _num(r.get("resting_hr"))
        out.append(rec)
    return out


def _num(v: Any) -> float | None:
    try:
        f = float(v)
        return None if f != f else f
    except Exception:  # noqa: BLE001
        return None


def get_health_history(args: dict[str, Any], ctx: ToolContext, obs: dict[str, Any]) -> dict[str, Any]:
    user_id = str(args.get("user_id") or ctx.user_id)
    if user_id != ctx.user_id:
        raise ValidationError("只能读取当前授权用户的数据，不能查询其他用户。", code="unauthorized_user")
    target_s = str(args.get("target_date") or ctx.target_date)
    try:
        target = date.fromisoformat(target_s[:10])
    except Exception:  # noqa: BLE001
        raise ValidationError("target_date 必须是 YYYY-MM-DD")
    days = int(args.get("days") or 7)
    if not (1 <= days <= 14):
        raise ValidationError("days 需在 1–14 之间")
    known = set(obs["surveys"]["pid"].unique()) | set(obs["sleep"]["pid"].unique())
    if user_id not in known:
        raise ToolError(f"未找到用户 {user_id} 的历史数据。", code="user_not_found")
    records = _records_for_history(obs, user_id, target, days)
    available = [r["date"] for r in records if any(k in r for k in ("survey", "sleep", "steps", "resting_hr"))]
    latest = None
    for r in reversed(records):
        if "survey" in r:
            latest = {"date": r["date"], **r["survey"]}
            break
    max_obs = None
    for key, col in [("surveys", "target_date"), ("sleep", "sleep_date"), ("steps", "date"), ("heart_rate", "date")]:
        df = obs[key]
        if len(df):
            m = pd.to_datetime(df[col]).max()
            max_obs = m if max_obs is None else max(max_obs, m)
    stale = bool(max_obs is not None and pd.Timestamp(target) > max_obs + pd.Timedelta(days=30))
    note = "只返回目标日之前的健康/行为摘要；不返回目标日问卷标签或全天汇总。"
    if stale:
        note += " 目标日距最后可用观测超过30天，历史数据已过期。"
    return {
        "user_id": user_id,
        "as_of": f"{target_s}T09:00:00",
        "window_days": days,
        "records": records,
        "available_days": available,
        "available_count": len(available),
        "latest_survey": latest,
        "stale_history": stale,
        "source": "Human Rhythms cleaned observations (surveys, main sleep, Fitbit steps, resting HR)",
        "note": note,
    }
