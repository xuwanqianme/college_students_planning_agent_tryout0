"""predict_state tool: builds features internally and calls the self-trained model."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..data.features import build_pid_features
from ..ml.inference import overall_confidence, predict_from_features
from .context import ToolContext
from .errors import ToolError, ValidationError

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "weather_cache"
SUPPORTED_RUNTIME_KEYS = {
    "sleep_last_night_minutes",
    "sleep_efficiency",
    "resting_hr",
    "steps_prev_day_total",
    "steps_today_until_T",
    "source",
    "health_app_record_id",
}


def _load_weather_ref(ref: str | None) -> dict[str, Any] | None:
    if not ref:
        return None
    name = Path(str(ref)).name
    if not name.endswith(".json"):
        name += ".json"
    path = CACHE_DIR / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _tz_decision(target: str, tz_name: str) -> str:
    try:
        tz = ZoneInfo(tz_name or "America/New_York")
        dt = datetime.fromisoformat(target + "T09:00:00").replace(tzinfo=tz)
        return dt.isoformat(timespec="seconds")
    except Exception:  # noqa: BLE001
        return target + "T09:00:00"


def predict_state(
    args: dict[str, Any],
    ctx: ToolContext,
    obs: dict[str, Any],
    artifact: dict[str, Any],
    store: Any,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_id = str(args.get("user_id") or ctx.user_id)
    if user_id != ctx.user_id:
        raise ValidationError("只能预测当前授权用户，不能查询其他用户。", code="unauthorized_user")
    target_s = str(args.get("target_date") or ctx.target_date)
    try:
        target = datetime.fromisoformat(target_s[:10]).date()
    except Exception:  # noqa: BLE001
        raise ValidationError("target_date 必须是 YYYY-MM-DD")
    target_ts = pd.Timestamp(target)

    decision = args.get("decision_time")
    if not decision:
        raise ValidationError("decision_time 必填，且必须为目标日 09:00。")
    try:
        dt = datetime.fromisoformat(str(decision).replace("Z", "+00:00"))
    except Exception:  # noqa: BLE001
        raise ValidationError("decision_time 必须是 ISO8601 日期时间。")
    if dt.date() != target:
        raise ValidationError("decision_time 的日期必须等于 target_date。")
    if dt.hour != 9 or dt.minute != 0:
        raise ValidationError("预测时点固定为目标日 09:00，不支持其他时点；如要改时点需重算特征并重训。", code="fixed_decision_time")
    decision_time = _tz_decision(target_s[:10], ctx.timezone)

    known = set(obs["surveys"]["pid"].unique()) | set(obs["sleep"]["pid"].unique())
    if user_id not in known:
        raise ToolError(f"未找到用户 {user_id} 的可预测数据。", code="user_not_found")

    runtime_context = args.get("runtime_context") or {}
    if not isinstance(runtime_context, dict):
        raise ValidationError("runtime_context 必须是对象")
    ignored = sorted(k for k in runtime_context if k not in SUPPORTED_RUNTIME_KEYS)
    warnings: list[str] = []

    # Weather override from get_weather cache (D-1 daily + D 09:00 hourly only).
    weather_ref = args.get("weather_ref")
    override = _load_weather_ref(weather_ref)
    if weather_ref and override is None:
        warnings.append("weather_ref 对应的缓存不存在，模型将使用数据集天气（若有）。")

    # Build features internally: no D-day survey labels, only <D history + D pre-09:00 data.
    row_df = build_pid_features(user_id, obs, [target_ts], weather_override=override)
    if row_df.empty:
        raise ToolError("特征构建失败：目标日无可用行。", code="feature_build_failed")
    row = row_df.iloc[0].to_dict()

    # Runtime physiological overrides.
    # - source=user_report: fill sleep only when Fitbit is missing; conflicts keep Fitbit.
    # - source=manual / health_app: the user explicitly chose this source, so apply
    #   the provided values; conflicts with dataset Fitbit are surfaced, not hidden.
    applied: dict[str, Any] = {}
    src = str(runtime_context.get("source") or "user_report")
    if src not in ("user_report", "manual", "health_app"):
        raise ValidationError("runtime_context.source 只能是 user_report / manual / health_app")
    explicit = src in ("manual", "health_app")
    applied["source"] = src
    if runtime_context.get("health_app_record_id"):
        applied["health_app_record_id"] = str(runtime_context["health_app_record_id"])

    def _number(key: str, lo: float, hi: float, label: str) -> float:
        try:
            val = float(runtime_context[key])
        except Exception:  # noqa: BLE001
            raise ValidationError(f"{label} 必须是数字")
        if not (lo <= val <= hi):
            raise ValidationError(f"{label} 需在 {lo:g}–{hi:g} 之间")
        return val

    was_sleep_missing = bool(pd.isna(row.get("sleep_available")) or float(row.get("sleep_available") or 0) == 0)
    was_hr_missing = bool(pd.isna(row.get("hr_available")) or float(row.get("hr_available") or 0) == 0)
    was_steps_missing = bool(pd.isna(row.get("steps_available")) or float(row.get("steps_available") or 0) == 0)

    # ---- sleep minutes ----
    if runtime_context.get("sleep_last_night_minutes") is not None:
        sm = _number("sleep_last_night_minutes", 0, 900, "sleep_last_night_minutes")
        fitbit = row.get("sleep_minutes_asleep")
        if pd.isna(fitbit):
            row["sleep_minutes_asleep"] = sm
            row["sleep_available"] = 1
            if not pd.isna(row.get("sleep_minutes_roll7_mean")):
                row["sleep_minutes_dev_personal"] = sm - float(row["sleep_minutes_roll7_mean"])
            applied["sleep_last_night_minutes"] = {"value": sm, "source": src, "reason": "数据集中昨晚主睡眠缺失"}
            warnings.append(f"数据集中昨晚主睡眠缺失，已使用 {src} 提供的 {sm:.0f} 分钟（source={src}）。")
        elif explicit:
            diff = abs(float(fitbit) - sm)
            row["sleep_minutes_asleep"] = sm
            row["sleep_available"] = 1
            if not pd.isna(row.get("sleep_minutes_roll7_mean")):
                row["sleep_minutes_dev_personal"] = sm - float(row["sleep_minutes_roll7_mean"])
            applied["sleep_last_night_minutes"] = {"value": sm, "source": src, "dataset_value": float(fitbit), "used": src}
            if diff > 30:
                warnings.append(
                    f"数据集昨晚睡眠 {float(fitbit):.0f} 分钟与 {src} 提供的 {sm:.0f} 分钟相差 {diff:.0f} 分钟；已按用户选择的 {src} 使用（冲突已记录，非静默覆盖）。"
                )
        else:
            diff = abs(float(fitbit) - sm)
            if diff > 30:
                warnings.append(
                    f"Fitbit 昨晚睡眠 {float(fitbit):.0f} 分钟与用户自述 {sm:.0f} 分钟相差 {diff:.0f} 分钟；模型保留 Fitbit 值，未静默覆盖。"
                )
                applied["sleep_conflict"] = {"fitbit": float(fitbit), "user_report": sm, "used": "fitbit"}
            else:
                applied["sleep_conflict"] = {"fitbit": float(fitbit), "user_report": sm, "used": "fitbit", "difference_minutes": diff}

    # ---- sleep efficiency ----
    if runtime_context.get("sleep_efficiency") is not None:
        eff = _number("sleep_efficiency", 0, 100, "sleep_efficiency")
        old = row.get("sleep_efficiency")
        if explicit or pd.isna(old):
            row["sleep_efficiency"] = eff
            if not pd.isna(row.get("sleep_efficiency_roll7_mean")):
                row["sleep_efficiency_dev_personal"] = eff - float(row["sleep_efficiency_roll7_mean"])
            applied["sleep_efficiency"] = {"value": eff, "source": src, **({"dataset_value": float(old)} if not pd.isna(old) else {})}
            if explicit and not pd.isna(old) and abs(float(old) - eff) > 5:
                warnings.append(f"数据集睡眠效率 {float(old):.1f}% 与 {src} 的 {eff:.1f}% 不同；已按 {src} 使用。")

    # ---- resting heart rate ----
    if runtime_context.get("resting_hr") is not None:
        hr = _number("resting_hr", 25, 220, "resting_hr")
        old = row.get("resting_hr_prev")
        if explicit or pd.isna(old):
            row["resting_hr_prev"] = hr
            row["hr_available"] = 1
            if not pd.isna(row.get("resting_hr_roll7_mean")):
                row["resting_hr_deviation_personal"] = hr - float(row["resting_hr_roll7_mean"])
            applied["resting_hr"] = {"value": hr, "source": src, **({"dataset_value": float(old)} if not pd.isna(old) else {})}
            if explicit and not pd.isna(old) and abs(float(old) - hr) > 8:
                warnings.append(f"数据集静息心率 {float(old):.0f} bpm 与 {src} 的 {hr:.0f} bpm 不同；已按 {src} 使用。")

    # ---- steps ----
    if runtime_context.get("steps_prev_day_total") is not None:
        sp = _number("steps_prev_day_total", 0, 60000, "steps_prev_day_total")
        old = row.get("steps_prev_day_total")
        if explicit or pd.isna(old):
            row["steps_prev_day_total"] = sp
            if not pd.isna(row.get("steps_roll7_mean")):
                row["steps_deviation_personal"] = sp - float(row["steps_roll7_mean"])
            applied["steps_prev_day_total"] = {"value": sp, "source": src, **({"dataset_value": float(old)} if not pd.isna(old) else {})}
            if explicit and not pd.isna(old) and abs(float(old) - sp) > 1500:
                warnings.append(f"数据集昨日步数 {float(old):.0f} 与 {src} 的 {sp:.0f} 不同；已按 {src} 使用。")
    if runtime_context.get("steps_today_until_T") is not None:
        st = _number("steps_today_until_T", 0, 10000, "steps_today_until_T")
        old = row.get("steps_today_until_T")
        if explicit or pd.isna(old):
            row["steps_today_until_T"] = st
            applied["steps_today_until_T"] = {"value": st, "source": src, **({"dataset_value": float(old)} if not pd.isna(old) else {})}
            if explicit and not pd.isna(old) and abs(float(old) - st) > 300:
                warnings.append(f"数据集今日9点前步数 {float(old):.0f} 与 {src} 的 {st:.0f} 不同；已按 {src} 使用。")

    # Availability flags / completeness: each newly available group adds 1/6.
    sleep_now = not pd.isna(row.get("sleep_minutes_asleep"))
    hr_now = not pd.isna(row.get("resting_hr_prev"))
    steps_now = not pd.isna(row.get("steps_prev_day_total")) and not pd.isna(row.get("steps_today_until_T"))
    if sleep_now:
        row["sleep_available"] = 1
    if hr_now:
        row["hr_available"] = 1
    if steps_now:
        row["steps_available"] = 1
    added = 0
    if was_sleep_missing and sleep_now:
        added += 1
    if was_hr_missing and hr_now:
        added += 1
    if was_steps_missing and steps_now:
        added += 1
    if added:
        row["data_completeness"] = min(1.0, float(row.get("data_completeness") or 0.0) + added / 6.0)

    if ignored:
        warnings.append("以下 runtime_context 字段不作为模型特征，已交给 Agent/规划器处理：" + "、".join(ignored))

    # Predict using persisted model.
    pred = predict_from_features(artifact, row)
    warnings.extend(pred["warnings"])
    if target_ts > pd.Timestamp(ctx.current_date) + pd.Timedelta(days=7):
        warnings.append("目标日距当前会话日期超过7天，未来信息有限，预测不确定性较高。")
    if not override and target_s[:10] > "2023-01-16":
        warnings.append("目标日超出数据集天气覆盖范围，且未提供天气缓存；天气特征按缺失处理。")

    prediction_id = store.next_prediction_id(user_id, target_s[:10])
    generated_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if src == "health_app":
        health_label = f"模拟健康App读取（virtual_health_app，record={applied.get('health_app_record_id', 'random')}；非真实数据）"
    elif src == "manual":
        health_label = "用户手动输入（manual）"
    elif any(k in applied for k in ("sleep_last_night_minutes", "sleep_efficiency", "resting_hr", "steps_prev_day_total", "steps_today_until_T")):
        health_label = "用户口述补充（user_report）+ 数据集其余特征"
    else:
        health_label = "Human Rhythms 数据集回放（Fitbit/问卷特征）"
    output = {
        "prediction_id": prediction_id,
        "user_id": user_id,
        "target_date": target_s[:10],
        "decision_time": decision_time,
        "predictions": pred["predictions"],
        "overall_confidence": overall_confidence(pred["predictions"]),
        "top_factors": pred["top_factors"],
        "top_factor_labels": pred["top_factor_labels"],
        "missing_features": pred["missing_features"],
        "ignored_context": ignored,
        "data_completeness": pred["data_completeness"],
        "model_version": artifact.get("version", "state_model_v1"),
        "generated_at": generated_at,
        "warnings": warnings,
        "runtime_context_applied": applied,
        "health_source": src,
        "health_app_record_id": applied.get("health_app_record_id"),
        "weather_ref": weather_ref,
        "weather_source": (override or {}).get("source") if override else (ctx.last_weather or {}).get("source"),
        "data_sources": {
            "model": artifact.get("version"),
            "history": "Human Rhythms cleaned observations (D-1 and earlier; D pre-09:00 sleep/steps)",
            "health": health_label,
            "weather": (override or {}).get("source") if override else "dataset weather (if available)",
            "events": "UVA academic calendar (known in advance) + COVID lag",
        },
        "note": "状态为基于历史数据与自建模型的日级估计，不是医学诊断；分数只来自 predict_state。",
    }
    store.save_prediction(output, ctx.session_id)
    ctx.last_prediction = output
    ctx.tool_outputs["predict_state"] = output
    return output
