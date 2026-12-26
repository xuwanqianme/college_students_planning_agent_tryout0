"""Campus events + COVID lag tool.  Events are known in advance; COVID is lagged."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from .errors import ToolError


def get_external_events(
    target_date: str,
    obs: dict[str, Any],
    planned_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    try:
        target = date.fromisoformat(str(target_date)[:10])
    except Exception:  # noqa: BLE001
        raise ToolError("target_date 必须是 YYYY-MM-DD", code="invalid_date")
    ts = target.strftime("%Y-%m-%d")
    prev_ts = (target - timedelta(days=1)).strftime("%Y-%m-%d")
    ev = obs.get("events")
    cv = obs.get("covid")
    flags = {"is_exam": 0, "is_break": 0, "is_no_classes": 0, "is_campus_event": 0, "campus_event_count": 0}
    source = "Human Rhythms Additional_Data/University_Events.csv (UVA academic calendar; known in advance)"
    if ev is not None and not ev.empty:
        row = ev[ev["date"] == ts]
        if not row.empty:
            r = row.iloc[0]
            flags = {
                "is_exam": int(r["is_exam"]),
                "is_break": int(r["is_break"]),
                "is_no_classes": int(r["is_no_classes"]),
                "is_campus_event": int(r["is_campus_event"]),
                "campus_event_count": int(r["campus_event_count"]),
            }
        else:
            source = "no campus event on this date (calendar coverage checked)"
    else:
        source = "campus calendar unavailable"

    covid = {"covid_cases_prev_day": None, "covid_cases_7d_avg": None, "note": "COVID series ends 2022-01-13; later dates are missing."}
    if cv is not None and not cv.empty:
        row = cv[cv["date"] == prev_ts]
        if not row.empty:
            r = row.iloc[0]
            covid["covid_cases_prev_day"] = float(r["covid_cases"]) if r["covid_cases"] == r["covid_cases"] else None
            covid["covid_cases_7d_avg"] = float(r["covid_cases_7d_avg"]) if r["covid_cases_7d_avg"] == r["covid_cases_7d_avg"] else None

    labels = []
    if flags["is_exam"]:
        labels.append("期末考试")
    if flags["is_break"]:
        labels.append("假期")
    if flags["is_no_classes"]:
        labels.append("停课/线上")
    if flags["is_campus_event"] and not labels:
        labels.append("校园活动")
    return {
        "target_date": ts,
        "flags": flags,
        "labels": labels,
        "campus_event_count": flags["campus_event_count"],
        "covid": covid,
        "planned_events": planned_events or [],
        "source": source,
        "note": "校园日历事件可提前获知；疫情指标只使用前一日与截至前一日的7日均值，不使用未来数据。",
    }
