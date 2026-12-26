"""Leakage-safe feature engineering for day-level state prediction.

Prediction time is fixed at 09:00 local time on the target day D.

Allowed for D:
- surveys from D-1 and earlier;
- main sleep that ended on D at or before 09:00;
- steps from D-1 and D before 09:00;
- resting heart rate from D-1 and earlier;
- D-1 daily weather and D 09:00 hourly weather;
- campus events known in advance for D;
- COVID lag indicators (D-1 and 7-day average up to D-1).

NOT allowed for D: the D survey (any Q), D full-day weather, D full-day
steps/activity, future events/labels.  Every survey feature below is shifted
or rolled with a left-closed window so that D is never included.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
TARGETS = ["sleep_quality", "physical_energy", "cognitive_energy"]
SURVEY_VARS = [
    "sleep_quality",
    "cognitive_energy",
    "physical_energy",
    "emotional_energy",
    "q6_professional",
    "q6_social",
    "q6_physical",
    "q6_leisure",
    "q7_mental_demand",
    "q8_physical_demand",
    "q9_pace",
]

# (feature name, group, description)
FEATURE_SPECS: list[tuple[str, str, str]] = [
    # time / context
    ("day_of_week", "time", "0=Monday ... 6=Sunday"),
    ("is_weekend", "time", "1 if Saturday/Sunday"),
    ("month", "time", "calendar month"),
    ("semester_week", "time", "weeks since 2021-09-01 (academic calendar proxy)"),
    ("days_since_start", "time", "days since 2021-09-01"),
    ("days_since_last_survey", "time", "days since the latest survey before D"),
    ("n_valid_days_7", "time", "number of survey days in the previous 7 days"),
    ("n_valid_days_14", "time", "number of survey days in the previous 14 days"),
    ("data_completeness", "time", "fraction of available feature groups (6 groups)"),
    # historical surveys (D-1 and earlier)
    ("q2_prev1", "survey_history", "sleep quality on the latest survey before D"),
    ("q3_prev1", "survey_history", "cognitive energy on the latest survey before D"),
    ("q4_prev1", "survey_history", "physical energy on the latest survey before D"),
    ("q5_prev1", "survey_history", "emotional energy on the latest survey before D"),
    ("q2_roll7_mean", "survey_history", "7-day mean sleep quality before D"),
    ("q3_roll7_mean", "survey_history", "7-day mean cognitive energy before D"),
    ("q4_roll7_mean", "survey_history", "7-day mean physical energy before D"),
    ("q5_roll7_mean", "survey_history", "7-day mean emotional energy before D"),
    ("q2_roll7_median", "survey_history", "7-day median sleep quality before D"),
    ("q3_roll7_median", "survey_history", "7-day median cognitive energy before D"),
    ("q4_roll7_median", "survey_history", "7-day median physical energy before D"),
    ("q5_roll7_median", "survey_history", "7-day median emotional energy before D"),
    ("q2_roll7_std", "survey_history", "7-day std of sleep quality before D"),
    ("q3_roll7_std", "survey_history", "7-day std of cognitive energy before D"),
    ("q4_roll7_std", "survey_history", "7-day std of physical energy before D"),
    ("q5_roll7_std", "survey_history", "7-day std of emotional energy before D"),
    ("q2_roll14_median", "survey_history", "14-day median sleep quality before D"),
    ("q3_roll14_median", "survey_history", "14-day median cognitive energy before D"),
    ("q4_roll14_median", "survey_history", "14-day median physical energy before D"),
    ("q5_roll14_median", "survey_history", "14-day median emotional energy before D"),
    ("q2_dev_prev1_roll7", "survey_history", "q2_prev1 minus 7-day median (personal deviation)"),
    ("q3_dev_prev1_roll7", "survey_history", "q3_prev1 minus 7-day median (personal deviation)"),
    ("q4_dev_prev1_roll7", "survey_history", "q4_prev1 minus 7-day median (personal deviation)"),
    ("q6_professional_prev1", "survey_history", "professional activity level on latest prior survey"),
    ("q6_social_prev1", "survey_history", "social activity level on latest prior survey"),
    ("q6_physical_prev1", "survey_history", "physical activity level on latest prior survey"),
    ("q6_leisure_prev1", "survey_history", "other leisure level on latest prior survey"),
    ("q7_mental_demand_prev1", "survey_history", "mental demand on latest prior survey"),
    ("q8_physical_demand_prev1", "survey_history", "physical demand on latest prior survey"),
    ("q9_pace_prev1", "survey_history", "pace/rush on latest prior survey"),
    ("q6_professional_roll7_mean", "survey_history", "7-day mean professional activity"),
    ("q6_social_roll7_mean", "survey_history", "7-day mean social activity"),
    ("q6_physical_roll7_mean", "survey_history", "7-day mean physical activity"),
    ("q6_leisure_roll7_mean", "survey_history", "7-day mean other leisure"),
    ("q7_mental_demand_roll7_mean", "survey_history", "7-day mean mental demand"),
    ("q8_physical_demand_roll7_mean", "survey_history", "7-day mean physical demand"),
    ("q9_pace_roll7_mean", "survey_history", "7-day mean pace/rush"),
    # sleep
    ("sleep_minutes_asleep", "sleep", "main sleep minutes asleep ending on D before 09:00"),
    ("sleep_efficiency", "sleep", "main sleep efficiency (%)"),
    ("sleep_minutes_in_bed", "sleep", "main sleep minutes in bed"),
    ("sleep_minutes_awake", "sleep", "main sleep minutes awake"),
    ("sleep_minutes_to_fall_asleep", "sleep", "main sleep minutes to fall asleep"),
    ("sleep_start_clock", "sleep", "sleep start clock minute of day"),
    ("sleep_end_clock", "sleep", "sleep end clock minute of day"),
    ("sleep_midpoint", "sleep", "sleep midpoint clock minute of day"),
    ("sleep_minutes_dev_personal", "sleep", "minutes asleep minus personal 7-night mean"),
    ("sleep_efficiency_dev_personal", "sleep", "efficiency minus personal 7-night mean"),
    ("sleep_minutes_roll7_mean", "sleep", "personal 7-night mean minutes asleep"),
    ("sleep_minutes_roll7_std", "sleep", "personal 7-night std of minutes asleep"),
    ("sleep_efficiency_roll7_mean", "sleep", "personal 7-night mean efficiency"),
    ("sleep_available", "sleep", "1 if main sleep ended by 09:00 on D"),
    # heart rate
    ("resting_hr_prev", "heart_rate", "resting heart rate on D-1"),
    ("resting_hr_roll7_mean", "heart_rate", "7-day mean resting heart rate before D"),
    ("resting_hr_deviation_personal", "heart_rate", "resting_hr_prev minus 7-day mean"),
    ("hr_available", "heart_rate", "1 if resting heart rate available"),
    # steps
    ("steps_prev_day_total", "steps", "steps total on D-1"),
    ("steps_today_until_T", "steps", "steps on D before 09:00"),
    ("steps_roll7_mean", "steps", "7-day mean daily steps before D"),
    ("steps_roll7_std", "steps", "7-day std of daily steps before D"),
    ("steps_deviation_personal", "steps", "steps_prev_day_total minus 7-day mean"),
    ("steps_available", "steps", "1 if steps features available"),
    # weather
    ("weather_temp_mean_prev", "weather", "D-1 daily mean temperature (C)"),
    ("weather_temp_max_prev", "weather", "D-1 daily max temperature (C)"),
    ("weather_temp_min_prev", "weather", "D-1 daily min temperature (C)"),
    ("weather_apparent_mean_prev", "weather", "D-1 daily mean apparent temperature (C)"),
    ("weather_precip_mm_prev", "weather", "D-1 precipitation (mm)"),
    ("weather_wind_kmh_prev", "weather", "D-1 max wind speed (km/h)"),
    ("weather_humidity_prev", "weather", "D-1 mean relative humidity (%)"),
    ("weather_cloud_prev", "weather", "D-1 mean cloud cover (%)"),
    ("weather_code_prev", "weather", "D-1 WMO weather code"),
    ("weather_temp_09", "weather", "D 09:00 hourly temperature (C)"),
    ("weather_apparent_09", "weather", "D 09:00 hourly apparent temperature (C)"),
    ("weather_precip_09", "weather", "D 09:00 hourly precipitation (mm)"),
    ("weather_wind_09", "weather", "D 09:00 hourly wind speed (km/h)"),
    ("weather_humidity_09", "weather", "D 09:00 hourly relative humidity (%)"),
    ("weather_cloud_09", "weather", "D 09:00 hourly cloud cover (%)"),
    ("weather_code_09", "weather", "D 09:00 WMO weather code"),
    ("weather_available", "weather", "1 if both D-1 daily and D 09:00 weather are available"),
    # events
    ("is_exam", "events", "D is a final-exam day"),
    ("is_break", "events", "D is a fall/thanksgiving/spring break day"),
    ("is_campus_event", "events", "D has a known campus calendar event"),
    ("campus_event_count", "events", "number of known campus events on D"),
    # covid
    ("covid_cases_prev_day", "covid", "new confirmed cases on D-1 (campus county series)"),
    ("covid_cases_7d_avg", "covid", "7-day average cases up to D-1"),
]

FEATURE_NAMES = [f[0] for f in FEATURE_SPECS]
FEATURE_GROUP = {f[0]: f[1] for f in FEATURE_SPECS}
FEATURE_DESCRIPTION = {f[0]: f[2] for f in FEATURE_SPECS}
HISTORY_FEATURES = [
    n
    for n, g, _ in FEATURE_SPECS
    if g in {"survey_history", "sleep", "heart_rate", "steps"}
] + ["days_since_last_survey", "n_valid_days_7", "n_valid_days_14", "data_completeness"]
# weather/events/covid/time-of-calendar are retained in cold-start mode.

WEATHER_DAILY_MAP = {
    "weather_temp_mean_prev": "temp_mean_c",
    "weather_temp_max_prev": "temp_max_c",
    "weather_temp_min_prev": "temp_min_c",
    "weather_apparent_mean_prev": "apparent_mean_c",
    "weather_precip_mm_prev": "precip_mm",
    "weather_wind_kmh_prev": "wind_max_kmh",
    "weather_humidity_prev": "humidity_mean",
    "weather_cloud_prev": "cloud_mean",
    "weather_code_prev": "weather_code_daily",
}
WEATHER_HOURLY_MAP = {
    "weather_temp_09": "temp_c",
    "weather_apparent_09": "apparent_c",
    "weather_precip_09": "precip_mm",
    "weather_wind_09": "wind_kmh",
    "weather_humidity_09": "humidity",
    "weather_cloud_09": "cloud",
    "weather_code_09": "weather_code",
}
TIME_FEATURES = ["day_of_week", "is_weekend", "month", "semester_week", "days_since_start"]
COLD_START_KEEP = [n for n in FEATURE_NAMES if n not in HISTORY_FEATURES]


def _empty_daily(idx: pd.DatetimeIndex) -> pd.DataFrame:
    d = pd.DataFrame(index=idx)
    d.index.name = "target_date"
    return d


def _build_pid_daily(
    pid: str,
    obs: dict[str, Any],
    idx: pd.DatetimeIndex,
    weather_override: dict[str, Any] | None = None,
) -> pd.DataFrame:
    d = _empty_daily(idx)
    d["day_of_week"] = idx.day_of_week
    d["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    d["month"] = idx.month
    origin = pd.Timestamp("2021-09-01")
    d["days_since_start"] = (idx - origin).days
    d["semester_week"] = np.floor((idx - origin).days / 7.0) + 1

    # ---------------- surveys (strictly before D) ----------------
    surveys = obs["surveys"]
    s = surveys[surveys["pid"] == pid].drop_duplicates("target_date").set_index("target_date")
    s = s.reindex(idx)
    q = s[SURVEY_VARS].apply(pd.to_numeric, errors="coerce")
    q_alias = {
        "sleep_quality": "q2",
        "cognitive_energy": "q3",
        "physical_energy": "q4",
        "emotional_energy": "q5",
    }
    for var in SURVEY_VARS:
        ser = q[var]
        key = q_alias.get(var, var)
        d[f"{key}_prev1"] = ser.ffill().shift(1)
        if var in q_alias:
            d[f"{key}_roll7_mean"] = ser.rolling(7, min_periods=1).mean().shift(1)
            d[f"{key}_roll7_median"] = ser.rolling(7, min_periods=1).median().shift(1)
            d[f"{key}_roll7_std"] = ser.rolling(7, min_periods=2).std().shift(1)
            d[f"{key}_roll14_median"] = ser.rolling(14, min_periods=1).median().shift(1)
        elif var in ("q6_professional", "q6_social", "q6_physical", "q6_leisure"):
            d[f"{var}_roll7_mean"] = ser.rolling(7, min_periods=1).mean().shift(1)
        elif var in ("q7_mental_demand", "q8_physical_demand", "q9_pace"):
            d[f"{var}_roll7_mean"] = ser.rolling(7, min_periods=1).mean().shift(1)
    for key in ("q2", "q3", "q4"):
        d[f"{key}_dev_prev1_roll7"] = d[f"{key}_prev1"] - d[f"{key}_roll7_median"]

    survey_present = q["sleep_quality"].notna()
    last_survey = pd.Series(idx, index=idx).where(survey_present).ffill().shift(1)
    d["days_since_last_survey"] = (idx - last_survey).dt.days
    d["n_valid_days_7"] = survey_present.rolling(7, min_periods=1).sum().shift(1)
    d["n_valid_days_14"] = survey_present.rolling(14, min_periods=1).sum().shift(1)

    # ---------------- sleep ----------------
    sleep = obs["sleep"]
    sl = sleep[sleep["pid"] == pid].drop_duplicates("sleep_date").set_index("sleep_date")
    sl_all = sl.reindex(idx)
    sl_cur = sl[sl["sleep_available_at_0900"].astype(bool)].reindex(idx)
    for src, dst in [
        ("minutes_asleep", "sleep_minutes_asleep"),
        ("efficiency", "sleep_efficiency"),
        ("minutes_in_bed", "sleep_minutes_in_bed"),
        ("minutes_awake", "sleep_minutes_awake"),
        ("minutes_to_fall_asleep", "sleep_minutes_to_fall_asleep"),
        ("start_clock", "sleep_start_clock"),
        ("end_clock", "sleep_end_clock"),
        ("sleep_midpoint", "sleep_midpoint"),
    ]:
        d[dst] = sl_cur[src]
    roll7_min = sl_all["minutes_asleep"].rolling(7, min_periods=1).mean().shift(1)
    roll7_eff = sl_all["efficiency"].rolling(7, min_periods=1).mean().shift(1)
    d["sleep_minutes_roll7_mean"] = roll7_min
    d["sleep_minutes_roll7_std"] = sl_all["minutes_asleep"].rolling(7, min_periods=2).std().shift(1)
    d["sleep_efficiency_roll7_mean"] = roll7_eff
    d["sleep_minutes_dev_personal"] = d["sleep_minutes_asleep"] - roll7_min
    d["sleep_efficiency_dev_personal"] = d["sleep_efficiency"] - roll7_eff
    d["sleep_available"] = d["sleep_minutes_asleep"].notna().astype(int)

    # ---------------- heart rate ----------------
    hr = obs["heart_rate"]
    h = hr[hr["pid"] == pid].drop_duplicates("date").set_index("date")["resting_hr"].reindex(idx)
    d["resting_hr_prev"] = h.shift(1)
    d["resting_hr_roll7_mean"] = h.rolling(7, min_periods=1).mean().shift(1)
    d["resting_hr_deviation_personal"] = d["resting_hr_prev"] - d["resting_hr_roll7_mean"]
    d["hr_available"] = d["resting_hr_prev"].notna().astype(int)

    # ---------------- steps ----------------
    steps = obs["steps"]
    st = steps[steps["pid"] == pid].drop_duplicates("date").set_index("date")
    st = st.reindex(idx)
    d["steps_prev_day_total"] = st["steps_total"].shift(1)
    d["steps_today_until_T"] = st["steps_until_09"]
    d["steps_roll7_mean"] = st["steps_total"].rolling(7, min_periods=1).mean().shift(1)
    d["steps_roll7_std"] = st["steps_total"].rolling(7, min_periods=2).std().shift(1)
    d["steps_deviation_personal"] = d["steps_prev_day_total"] - d["steps_roll7_mean"]
    d["steps_available"] = (
        d["steps_prev_day_total"].notna() & d["steps_today_until_T"].notna()
    ).astype(int)

    # ---------------- weather ----------------
    wd = obs["weather_daily"].drop_duplicates("date").set_index("date").reindex(idx)
    for feat, src in WEATHER_DAILY_MAP.items():
        d[feat] = wd[src].shift(1) if src in wd.columns else np.nan
    wh = obs["weather_hourly"]
    h09 = wh[wh["time"].dt.hour == 9].drop_duplicates("time").set_index("time")
    h09 = h09.reindex(idx + pd.Timedelta(hours=9))
    h09.index = idx
    for feat, src in WEATHER_HOURLY_MAP.items():
        d[feat] = h09[src] if src in h09.columns else np.nan
    d["weather_available"] = (
        d["weather_temp_mean_prev"].notna() & d["weather_temp_09"].notna()
    ).astype(int)

    # Optional live/forecast override (must be D-1 daily + D 09:00 hourly).
    if weather_override:
        daily_prev = weather_override.get("daily_prev") or {}
        hourly_09 = weather_override.get("hourly_09") or {}
        for feat, src in WEATHER_DAILY_MAP.items():
            if src in daily_prev and daily_prev[src] is not None:
                d[feat] = float(daily_prev[src])
        for feat, src in WEATHER_HOURLY_MAP.items():
            if src in hourly_09 and hourly_09[src] is not None:
                d[feat] = float(hourly_09[src])
        if d["weather_temp_mean_prev"].notna().any() and d["weather_temp_09"].notna().any():
            d["weather_available"] = 1

    # ---------------- events (known in advance) ----------------
    ev = obs["events"].drop_duplicates("date").set_index("date").reindex(idx)
    for col in ["is_exam", "is_break", "is_campus_event", "campus_event_count"]:
        d[col] = ev[col].fillna(0).astype(int) if col in ev.columns else 0
    ev_min, ev_max = obs["events"]["date"].min(), obs["events"]["date"].max()
    events_known = (idx >= ev_min) & (idx <= ev_max)
    # events_override can add a campus event flag (e.g. live mode); currently unused.

    # ---------------- covid (lagged) ----------------
    cv = obs["covid"].drop_duplicates("date").set_index("date").reindex(idx)
    d["covid_cases_prev_day"] = cv["covid_cases"].shift(1)
    d["covid_cases_7d_avg"] = cv["covid_cases_7d_avg"].shift(1)

    # ---------------- completeness ----------------
    groups = [
        d["q2_prev1"].notna(),
        d["sleep_available"].astype(bool),
        d["steps_available"].astype(bool),
        d["hr_available"].astype(bool),
        d["weather_available"].astype(bool),
        pd.Series(events_known, index=idx),
    ]
    d["data_completeness"] = sum(g.astype(float) for g in groups) / len(groups)

    # Clean aliases: only keep documented feature names.
    return d[FEATURE_NAMES].copy()


def _stale_target(target_date: pd.Timestamp, obs: dict[str, Any]) -> bool:
    """True if the target is far beyond the last available observation."""
    candidates = []
    for key, col in [
        ("surveys", "target_date"),
        ("sleep", "sleep_date"),
        ("steps", "date"),
        ("heart_rate", "date"),
    ]:
        df = obs[key]
        if len(df) and col in df.columns:
            candidates.append(pd.to_datetime(df[col]).max())
    if not candidates:
        return False
    last = max(candidates)
    return target_date > last + pd.Timedelta(days=30)


def build_pid_features(
    pid: str,
    obs: dict[str, Any],
    target_dates: list[pd.Timestamp] | pd.DatetimeIndex,
    weather_override: dict[str, Any] | None = None,
    cold_start: bool = False,
) -> pd.DataFrame:
    """Build features for one participant and one or more target dates."""
    target_dates = pd.DatetimeIndex(pd.to_datetime(target_dates)).normalize().unique().sort_values()
    if len(target_dates) == 0:
        return pd.DataFrame(columns=FEATURE_NAMES)
    stale = _stale_target(target_dates.max(), obs)
    if stale:
        # Far-future live mode: only keep recent context so stale 2021 data is
        # not silently treated as "yesterday".
        start = target_dates.min() - pd.Timedelta(days=30)
    else:
        start = target_dates.min() - pd.Timedelta(days=30)
        earliest = None
        for key, col in [("surveys", "target_date"), ("sleep", "sleep_date"), ("steps", "date"), ("heart_rate", "date")]:
            df = obs[key]
            if len(df) and col in df.columns:
                dmin = pd.to_datetime(df[col]).min()
                earliest = dmin if earliest is None else min(earliest, dmin)
        if earliest is not None:
            start = min(start, earliest - pd.Timedelta(days=30))
    idx = pd.date_range(start.normalize(), target_dates.max(), freq="D")
    daily = _build_pid_daily(pid, obs, idx, weather_override=weather_override)
    out = daily.loc[target_dates].copy()
    out.index.name = "target_date"
    out = out.reset_index()
    out.insert(0, "pid", pid)
    if cold_start or stale:
        out[HISTORY_FEATURES] = np.nan
        out["data_completeness"] = np.nan
    return out


def build_feature_table(
    obs: dict[str, Any],
    processed_dir: Path = PROCESSED_DIR,
    include_labels: bool = True,
) -> pd.DataFrame:
    """Build the training/evaluation feature table for all survey target dates."""
    surveys = obs["surveys"]
    frames = []
    for i, pid in enumerate(sorted(surveys["pid"].unique())):
        dates = surveys.loc[surveys["pid"] == pid, "target_date"].drop_duplicates().sort_values()
        f = build_pid_features(pid, obs, dates)
        if include_labels:
            lab = surveys[surveys["pid"] == pid][
                ["target_date"] + TARGETS + ["emotional_energy", "complete", "duplicate_count", "label_conflict"]
            ].drop_duplicates("target_date")
            f = f.merge(lab, on="target_date", how="left")
        frames.append(f)
        if (i + 1) % 20 == 0:
            print(f"  features: {i + 1}/{surveys['pid'].nunique()} participants", flush=True)
    table = pd.concat(frames, ignore_index=True)
    table["target_date"] = pd.to_datetime(table["target_date"])
    table = table.sort_values(["pid", "target_date"]).reset_index(drop=True)
    return table


def save_feature_schema(path: Path | None = None) -> None:
    path = path or PROCESSED_DIR / "feature_schema.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = {
        "targets": TARGETS,
        "prediction_time": "09:00 local time on target day D",
        "features": [
            {"name": n, "group": g, "description": desc} for n, g, desc in FEATURE_SPECS
        ],
        "history_features": HISTORY_FEATURES,
        "cold_start_keep": COLD_START_KEEP,
        "leakage_rules": [
            "D survey labels are never features; survey features use only dates < D.",
            "Only main sleep ending on D at or before 09:00 is used as the current-night feature.",
            "Steps on D are counted only before 09:00; D-1 totals are used for previous day.",
            "D full-day weather is not used; D-1 daily + D 09:00 hourly only.",
            "Events on D are allowed because campus calendars are known in advance.",
            "COVID indicators use D-1 and 7-day average up to D-1.",
        ],
    }
    path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")


def load_feature_table(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    df = pd.read_csv(processed_dir / "person_day.csv")
    df["target_date"] = pd.to_datetime(df["target_date"])
    return df
