"""Simulated health-app reader.

Reads a random record from `data/virtual_health/health_records.csv` (synthetic
data, NOT real participant data and NOT used for model training).  This is the
"agent reads a health app" external tool.  The returned `health_context` is
passed to `predict_state` as explicit runtime overrides (`source=health_app`).
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd

from .errors import ToolError, ValidationError

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "data" / "virtual_health" / "health_records.csv"
_CACHE: dict[str, Any] = {"mtime": None, "df": None}


def _load() -> pd.DataFrame:
    if not RECORDS.exists():
        raise ToolError(
            "未找到虚拟健康数据 data/virtual_health/health_records.csv；请先运行 scripts/generate_virtual_health.py。",
            code="virtual_health_missing",
        )
    mtime = RECORDS.stat().st_mtime
    if _CACHE["df"] is None or _CACHE["mtime"] != mtime:
        df = pd.read_csv(RECORDS, dtype={"user_id": str, "date": str, "record_id": str})
        _CACHE["df"] = df
        _CACHE["mtime"] = mtime
    return _CACHE["df"]


def read_health_app(
    user_id: str | None = None,
    target_date: str | None = None,
    record_id: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    df = _load()
    if record_id:
        sub = df[df["record_id"] == str(record_id)]
        if sub.empty:
            raise ToolError(f"未找到健康App记录 {record_id}。", code="health_record_not_found")
        row = sub.iloc[0]
        matched_date = True
    else:
        sub = df
        if user_id:
            sub = sub[sub["user_id"] == str(user_id)]
            if sub.empty:
                raise ToolError(f"虚拟健康数据中没有用户 {user_id} 的记录。", code="health_user_not_found")
        if target_date:
            exact = sub[sub["date"] == str(target_date)]
            if not exact.empty:
                sub = exact
                matched_date = True
            else:
                matched_date = False
        else:
            matched_date = False
        if sub.empty:
            raise ToolError("没有可用的虚拟健康记录。", code="health_no_records")
        rng = random.Random(seed) if seed is not None else random.SystemRandom()
        row = sub.iloc[rng.randrange(len(sub))]

    record = {
        "record_id": str(row["record_id"]),
        "user_id": str(row["user_id"]),
        "date": str(row["date"]),
        "source": "virtual_health_app",
        "simulated": True,
        "sleep_minutes_asleep": int(row["sleep_minutes_asleep"]),
        "sleep_efficiency": int(row["sleep_efficiency"]),
        "sleep_minutes_in_bed": int(row["sleep_minutes_in_bed"]),
        "resting_hr": int(row["resting_hr"]),
        "hrv_rmssd": int(row["hrv_rmssd"]),
        "steps_prev_day_total": int(row["steps_prev_day_total"]),
        "steps_today_until_T": int(row["steps_today_until_T"]),
        "active_minutes_prev_day": int(row["active_minutes_prev_day"]),
        "screen_minutes_prev_day": int(row["screen_minutes_prev_day"]),
    }
    health_context = {
        "sleep_last_night_minutes": record["sleep_minutes_asleep"],
        "sleep_efficiency": record["sleep_efficiency"],
        "resting_hr": record["resting_hr"],
        "steps_prev_day_total": record["steps_prev_day_total"],
        "steps_today_until_T": record["steps_today_until_T"],
        "health_app_record_id": record["record_id"],
        "source": "health_app",
    }
    note = "这是 scripts/generate_virtual_health.py 生成的模拟健康App数据，不是真实个人健康数据，也不用于模型训练。"
    if target_date and record["date"] != str(target_date):
        note += f" 目标日为 {target_date}，随机读到 {record['date']} 的记录；已按模拟值用于目标日。"
    elif target_date and record["date"] == str(target_date):
        note += f" 已匹配目标日 {target_date}。"
    return {
        "record": record,
        "health_context": health_context,
        "record_id": record["record_id"],
        "date_match": bool(target_date and record["date"] == str(target_date)),
        "source": "virtual_health_app",
        "simulated": True,
        "note": note,
        "display": (
            f"健康App记录 {record['record_id']}（{record['date']}）：睡眠 {record['sleep_minutes_asleep']} 分钟、"
            f"效率 {record['sleep_efficiency']}%、静息心率 {record['resting_hr']} bpm、"
            f"昨日步数 {record['steps_prev_day_total']}、今日9点前步数 {record['steps_today_until_T']}；"
            f"HRV {record['hrv_rmssd']} ms、活动 {record['active_minutes_prev_day']} 分钟、屏幕 {record['screen_minutes_prev_day']} 分钟（后三项仅展示）。"
        ),
    }
