"""Inference helper for the persisted state model artifact."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FEATURE_CN = {
    "q2_prev1": "上次睡眠质量",
    "q3_prev1": "上次认知精力",
    "q4_prev1": "上次体力精力",
    "q5_prev1": "上次情绪精力",
    "q2_roll7_mean": "近7日平均睡眠质量",
    "q2_roll7_median": "近7日睡眠质量中位数",
    "q2_roll14_median": "近14日睡眠质量中位数",
    "q2_roll7_std": "近7日睡眠质量波动",
    "q3_roll7_mean": "近7日平均认知精力",
    "q3_roll7_median": "近7日认知精力中位数",
    "q3_roll14_median": "近14日认知精力中位数",
    "q3_roll7_std": "近7日认知精力波动",
    "q4_roll7_mean": "近7日平均体力精力",
    "q4_roll7_median": "近7日体力精力中位数",
    "q4_roll14_median": "近14日体力精力中位数",
    "q4_roll7_std": "近7日体力精力波动",
    "q5_roll7_mean": "近7日平均情绪精力",
    "q5_roll14_median": "近14日情绪精力中位数",
    "q5_roll7_std": "近7日情绪精力波动",
    "q2_dev_prev1_roll7": "睡眠质量较近7日中位数偏差",
    "q3_dev_prev1_roll7": "认知精力较近7日中位数偏差",
    "q4_dev_prev1_roll7": "体力精力较近7日中位数偏差",
    "q7_mental_demand_prev1": "昨日心理负荷",
    "q9_pace_prev1": "昨日节奏紧迫感",
    "q8_physical_demand_prev1": "昨日体力负荷",
    "q7_mental_demand_roll7_mean": "近7日心理负荷",
    "q9_pace_roll7_mean": "近7日节奏紧迫感",
    "q8_physical_demand_roll7_mean": "近7日体力负荷",
    "q6_physical_roll7_mean": "近7日体育活动量",
    "q6_professional_roll7_mean": "近7日专业活动量",
    "q6_social_roll7_mean": "近7日社交活动量",
    "q6_leisure_roll7_mean": "近7日休闲活动量",
    "n_valid_days_14": "近14日有效问卷天数",
    "n_valid_days_7": "近7日有效问卷天数",
    "sleep_minutes_asleep": "昨晚睡眠时长",
    "sleep_efficiency": "昨晚睡眠效率",
    "sleep_minutes_dev_personal": "睡眠时长较个人基线偏差",
    "sleep_start_clock": "入睡时间",
    "sleep_midpoint": "睡眠中点",
    "steps_prev_day_total": "昨日步数",
    "steps_today_until_T": "今日9点前步数",
    "resting_hr_prev": "昨日静息心率",
    "weather_temp_09": "今日9点气温",
    "weather_temp_mean_prev": "昨日均温",
    "weather_precip_09": "今日9点降水",
    "weather_wind_kmh_prev": "昨日最大风速",
    "weather_wind_09": "今日9点风速",
    "weather_humidity_prev": "昨日湿度",
    "weather_humidity_09": "今日9点湿度",
    "weather_cloud_prev": "昨日云量",
    "weather_cloud_09": "今日9点云量",
    "weather_precip_mm_prev": "昨日降水",
    "weather_temp_max_prev": "昨日最高温",
    "weather_temp_min_prev": "昨日最低温",
    "weather_apparent_mean_prev": "昨日体感温度",
    "weather_apparent_09": "今日9点体感温度",
    "weather_code_prev": "昨日天气码",
    "weather_code_09": "今日9点天气码",
    "days_since_start": "距学期开始天数",
    "days_since_last_survey": "距上次问卷天数",
    "semester_week": "学期周",
    "month": "月份",
    "day_of_week": "星期",
    "is_weekend": "周末",
    "is_exam": "考试日",
    "is_break": "假期",
    "campus_event_count": "校园事件数",
    "days_since_last_survey": "距上次问卷天数",
    "data_completeness": "数据完整度",
    "q2_roll7_std": "近7日睡眠质量波动",
    "q3_roll7_std": "近7日认知精力波动",
    "q4_roll7_std": "近7日体力精力波动",
    "sleep_minutes_roll7_mean": "近7晚平均睡眠时长",
    "steps_roll7_mean": "近7日平均步数",
    "resting_hr_roll7_mean": "近7日平均静息心率",
    "day_of_week": "星期",
    "is_weekend": "周末",
    "month": "月份",
    "semester_week": "学期周",
    "covid_cases_prev_day": "昨日新增病例",
    "weather_humidity_prev": "昨日湿度",
    "weather_cloud_prev": "昨日云量",
    "q6_professional_prev1": "昨日专业活动量",
    "q6_social_prev1": "昨日社交活动量",
    "q6_physical_prev1": "昨日体育活动量",
    "q6_leisure_prev1": "昨日休闲活动量",
    "q8_physical_demand_prev1": "昨日体力负荷",
    "q9_pace_roll7_mean": "近7日节奏紧迫感",
    "q7_mental_demand_roll7_mean": "近7日心理负荷",
    "sleep_end_clock": "起床时间",
    "weather_wind_09": "今日9点风速",
    "weather_apparent_09": "今日9点体感温度",
    "weather_code_09": "今日9点天气码",
    "is_campus_event": "校园事件日",
    "global_median": "全局中位数",
}

KEY_FEATURES = [
    "q2_prev1",
    "sleep_minutes_asleep",
    "steps_prev_day_total",
    "resting_hr_prev",
    "weather_temp_09",
    "weather_temp_mean_prev",
]


def _row_dict(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    if isinstance(row, pd.Series):
        return row.to_dict()
    return dict(row)


def _get(row: dict[str, Any], name: str) -> float:
    v = row.get(name, np.nan)
    try:
        return float(v)
    except Exception:  # noqa: BLE001
        return float("nan")


def _clip(x: float, lo: float = 1.0, hi: float = 5.0) -> float:
    return float(min(max(x, lo), hi))


def _confidence(width: float, completeness: float, model_ok: bool) -> str:
    if model_ok and width <= 1.15 and completeness >= 0.66:
        return "high"
    if width <= 2.3 and completeness >= 0.45:
        return "medium"
    return "low"


# Features that prove a usable personal history exists.  If every one of them
# is missing (or data_completeness is zero), the row is a cold start and the
# per-target cold-start fallback is used instead of the main model.
_COLD_PROBE = [
    "q2_prev1",
    "q3_prev1",
    "q4_prev1",
    "sleep_minutes_asleep",
    "steps_prev_day_total",
    "resting_hr_prev",
]


def _is_cold_start(r: dict[str, Any]) -> bool:
    dc = _get(r, "data_completeness")
    if not np.isnan(dc) and dc <= 0.0:
        return True
    return all(np.isnan(_get(r, f)) for f in _COLD_PROBE)


def _cold_mask(df: pd.DataFrame) -> np.ndarray:
    """Vectorised version of :func:`_is_cold_start` for batch evaluation."""
    n = len(df)
    if "data_completeness" in df.columns:
        dc = df["data_completeness"].to_numpy(dtype=float)
        mask = (~np.isnan(dc)) & (dc <= 0.0)
    else:
        mask = np.zeros(n, dtype=bool)
    all_missing = np.ones(n, dtype=bool)
    for f in _COLD_PROBE:
        if f in df.columns:
            all_missing &= df[f].isna().to_numpy()
    return mask | all_missing


def _baseline_value(spec: dict[str, Any], r: dict[str, Any]) -> float:
    """Value of a baseline component for one row.

    ``kind == 'personal_median'`` reads ``feature`` from the row and falls back
    to ``fallback`` (the training global median) when the history is missing.
    ``kind == 'global_median'`` returns the constant ``value``.
    """
    kind = spec.get("kind", "personal_median")
    if kind == "global_median":
        return float(spec.get("value", spec.get("fallback", 3.0)))
    if kind == "personal_median":
        v = _get(r, str(spec["feature"]))
        return float(spec["fallback"]) if np.isnan(v) else float(v)
    if kind == "shrunk_personal_median":
        v = _get(r, str(spec["feature"]))
        fb = float(spec["fallback"])
        if np.isnan(v):
            return fb
        a = float(spec.get("alpha", 0.7))
        return a * float(v) + (1.0 - a) * fb
    raise ValueError(f"unknown baseline kind: {kind!r}")


def _baseline_values(spec: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    kind = spec.get("kind", "personal_median")
    if kind == "global_median":
        return np.full(len(df), float(spec.get("value", spec.get("fallback", 3.0))), dtype=float)
    if kind == "personal_median":
        v = df[str(spec["feature"])].to_numpy(dtype=float)
        return np.where(np.isnan(v), float(spec["fallback"]), v)
    if kind == "shrunk_personal_median":
        v = df[str(spec["feature"])].to_numpy(dtype=float)
        fb = float(spec["fallback"])
        a = float(spec.get("alpha", 0.7))
        return np.where(np.isnan(v), fb, a * v + (1.0 - a) * fb)
    raise ValueError(f"unknown baseline kind: {kind!r}")


def _spec_x(spec: dict[str, Any], X: np.ndarray, df: pd.DataFrame | None = None, r: dict[str, Any] | None = None) -> np.ndarray:
    """Select the feature columns a spec was trained on.

    Main specs use the artifact's full ``feature_names``; cold-start specs may
    declare their own (e.g. ``COLD_START_KEEP``).
    """
    names = spec.get("feature_names")
    if not names:
        return X
    if df is not None:
        return df[names].to_numpy(dtype=float)
    return np.array([[_get(r, n) for n in names]], dtype=float)  # type: ignore[arg-type]


def _spec_predict_one(spec: dict[str, Any], x: np.ndarray, r: dict[str, Any]) -> float:
    """Predict one row with a single target spec (main or cold-start)."""
    typ = spec.get("type")
    xs = _spec_x(spec, x, r=r)
    if typ == "personal_baseline":
        pred = _baseline_value(spec["baseline"], r)
    elif typ == "global_median":
        pred = float(spec.get("value", spec.get("fallback", 3.0)))
    elif typ == "ridge":
        z = spec["preprocessor"].transform(xs)
        pred = float(spec["model"].predict(z)[0])
    elif typ == "gbdt":
        pred = float(np.mean([m.predict(xs)[0] for m in spec["ensemble"]]))
    else:
        raise ValueError(f"unknown model spec type: {typ!r}")
    blend = spec.get("blend")
    if blend:
        w = float(blend.get("weight", 1.0))
        pred = w * pred + (1.0 - w) * _baseline_value(blend, r)
    return float(pred)


def _spec_predict_values(spec: dict[str, Any], df: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    """Vectorised prediction for a single target spec."""
    typ = spec.get("type")
    xs = _spec_x(spec, X, df=df)
    if typ == "personal_baseline":
        pred = _baseline_values(spec["baseline"], df)
    elif typ == "global_median":
        pred = np.full(len(df), float(spec.get("value", spec.get("fallback", 3.0))), dtype=float)
    elif typ == "ridge":
        z = spec["preprocessor"].transform(xs)
        pred = np.asarray(spec["model"].predict(z), dtype=float)
    elif typ == "gbdt":
        pred = np.mean([m.predict(xs) for m in spec["ensemble"]], axis=0)
    else:
        raise ValueError(f"unknown model spec type: {typ!r}")
    blend = spec.get("blend")
    if blend:
        base = _baseline_values(blend, df)
        w = float(blend.get("weight", 1.0))
        pred = w * pred + (1.0 - w) * base
    return np.asarray(pred, dtype=float)


def predict_batch(artifact: dict[str, Any], df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict raw (unclipped) scores for a feature table.

    Rows without usable personal history are routed to the per-target
    ``cold_start`` spec; all other rows use the main model spec.  This is the
    same routing used by :func:`predict_from_features` so offline evaluation
    and the predict_state tool agree.
    """
    names = artifact["feature_names"]
    X = df[names].to_numpy(dtype=float)
    cold = _cold_mask(df)
    out: dict[str, np.ndarray] = {}
    for target in artifact["targets"]:
        spec = artifact["models"][target]
        pred = _spec_predict_values(spec, df, X)
        cold_spec = spec.get("cold_start")
        if cold_spec is not None and bool(cold.any()):
            cold_pred = _spec_predict_values(cold_spec, df, X)
            pred = np.where(cold, cold_pred, pred)
        out[target] = pred
    return out


def _top_factors(spec: dict[str, Any], r: dict[str, Any], x: np.ndarray) -> list[str]:
    """Names of the three most relevant features for one row and one spec."""
    typ = spec.get("type")
    if typ == "global_median":
        return list(spec.get("feature_importance", {}).keys())[:3] or ["global_median"]
    if typ == "personal_baseline":
        f = spec.get("baseline", {}).get("feature")
        if f and not np.isnan(_get(r, f)):
            return [f]
        return list(spec.get("feature_importance", {}).keys())[:3]
    if typ == "ridge":
        pre = spec["preprocessor"]
        z = pre.transform(x)
        model = spec["model"]
        contrib = z[0] * model.coef_
        pairs = sorted(zip(pre.expanded_names_, contrib), key=lambda t: abs(t[1]), reverse=True)
        top: list[str] = []
        seen: set[str] = set()
        for name, _ in pairs:
            base = name.replace("missing__", "")
            if base in seen:
                continue
            if not np.isnan(_get(r, base)):
                seen.add(base)
                top.append(base)
            if len(top) >= 3:
                break
        if top:
            return top
    imp = spec.get("feature_importance", {})
    top = []
    for name, _ in sorted(imp.items(), key=lambda t: t[1], reverse=True):
        if not np.isnan(_get(r, name)):
            top.append(name)
        if len(top) >= 3:
            break
    if not top:
        top = list(imp.keys())[:3]
    return top


def predict_from_features(artifact: dict[str, Any], row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Run all three target models on one feature row.

    Returns predictions, intervals, confidence, top factors, missing features
    and warnings.  Scores always come from the persisted model.
    """
    r = _row_dict(row)
    names = artifact["feature_names"]
    x = np.array([[_get(r, n) for n in names]], dtype=float)
    out: dict[str, Any] = {}
    completeness = _get(r, "data_completeness")
    completeness = 0.0 if np.isnan(completeness) else completeness
    for target in artifact["targets"]:
        spec = artifact["models"][target]
        if _is_cold_start(r) and "cold_start" in spec:
            spec = spec["cold_start"]
        pred = _spec_predict_one(spec, x, r)
        top_factors = _top_factors(spec, r, x)
        pred = _clip(pred)
        q10 = float(spec.get("residual_q10", -0.8))
        q90 = float(spec.get("residual_q90", 0.8))
        lo = _clip(pred + q10)
        hi = _clip(pred + q90)
        if lo > pred:
            lo = pred
        if hi < pred:
            hi = pred
        width = hi - lo
        conf = _confidence(width, completeness, bool(spec.get("val_ok", True)))
        out[target] = {
            "score": round(pred, 2),
            "interval": [round(lo, 2), round(hi, 2)],
            "confidence": conf,
            "top_factors": top_factors[:3],
            "top_factor_labels": [FEATURE_CN.get(f, f) for f in top_factors[:3]],
            "interval_width": round(width, 2),
        }

    missing = [f for f in KEY_FEATURES if np.isnan(_get(r, f))]
    warnings: list[str] = []
    if np.isnan(_get(r, "q2_prev1")):
        warnings.append("缺少目标日之前的历史问卷，个人基线不可用。")
    if np.isnan(_get(r, "sleep_minutes_asleep")):
        warnings.append("昨晚主睡眠缺失或结束晚于09:00，睡眠相关特征不可用。")
    if np.isnan(_get(r, "steps_prev_day_total")):
        warnings.append("步数数据缺失。")
    if np.isnan(_get(r, "weather_temp_09")) or np.isnan(_get(r, "weather_temp_mean_prev")):
        warnings.append("天气数据缺失，天气相关特征不可用。")
    if completeness < 0.5:
        warnings.append("数据完整度偏低，预测不确定性较高。")
    return {
        "predictions": out,
        "top_factors": sorted(
            {f for v in out.values() for f in v["top_factors"]},
            key=lambda f: -sum(1 for v in out.values() if f in v["top_factors"]),
        )[:5],
        "top_factor_labels": [FEATURE_CN.get(f, f) for f in out["sleep_quality"]["top_factors"]],
        "missing_features": missing,
        "data_completeness": round(completeness, 3),
        "warnings": warnings,
    }


def overall_confidence(predictions: dict[str, Any]) -> str:
    order = {"low": 0, "medium": 1, "high": 2}
    vals = [order.get(v["confidence"], 0) for v in predictions.values()]
    if not vals:
        return "low"
    mean = sum(vals) / len(vals)
    if mean >= 1.6:
        return "high"
    if mean >= 0.9:
        return "medium"
    return "low"
