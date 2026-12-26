"""Data loaders for the Human Rhythms Dataset.

The raw dataset is a collection of per-participant CSV files plus a few
additional tables.  This module turns them into clean, canonical tables that
the feature builder and the runtime tools can share.

Only pandas/numpy are used here; no ML algorithm packages.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SURVEY_COL_PREFIX = {
    "Q2:": "sleep_quality",
    "Q3:": "cognitive_energy",
    "Q4:": "physical_energy",
    "Q5:": "emotional_energy",
    "Q6_5:": "q6_professional",
    "Q6_6:": "q6_social",
    "Q6_7:": "q6_physical",
    "Q6_8:": "q6_leisure",
    "Q7:": "q7_mental_demand",
    "Q8:": "q8_physical_demand",
    "Q9:": "q9_pace",
}
LABEL_COLS = ["sleep_quality", "physical_energy", "cognitive_energy", "emotional_energy"]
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
TARGETS = ["sleep_quality", "physical_energy", "cognitive_energy"]


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


def _rename_survey_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping: dict[str, str] = {}
    for col in df.columns:
        if col in ("PID", "ResponseID", "StartDate", "EndDate"):
            continue
        for prefix, name in SURVEY_COL_PREFIX.items():
            if col.startswith(prefix):
                mapping[col] = name
                break
    return df.rename(columns=mapping)


def read_surveys(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read, clean and de-duplicate daily surveys.

    Rules (from the project brief):
    - target_date = local date of StartDate;
    - for duplicate (pid, date): keep the complete row with the latest EndDate;
    - if duplicates disagree on the main labels, mark the group as conflicting
      and exclude it from main training/evaluation.
    """
    survey_dir = raw_dir / "Cleaned_Raw_Data" / "Surveys" / "Daily_Surveys"
    frames = []
    for path in sorted(survey_dir.glob("*.csv")):
        df = _read_csv(path)
        df["pid"] = path.stem
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw = _rename_survey_columns(raw)
    raw["start_dt"] = pd.to_datetime(raw["StartDate"], errors="coerce")
    raw["end_dt"] = pd.to_datetime(raw["EndDate"], errors="coerce")
    raw["target_date"] = raw["start_dt"].dt.normalize()
    for col in SURVEY_VARS:
        if col not in raw.columns:
            raw[col] = np.nan
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["pid", "target_date"]).copy()
    raw["complete"] = raw[["sleep_quality", "physical_energy", "cognitive_energy"]].notna().all(axis=1)

    # De-duplicate: keep latest EndDate (and complete row) per (pid, date).
    raw["_end_sort"] = raw["end_dt"].fillna(pd.Timestamp("1970-01-01"))
    raw = raw.sort_values(["pid", "target_date", "_end_sort", "complete"], ascending=[True, True, True, False])
    group_sizes = raw.groupby(["pid", "target_date"]).size()
    raw["duplicate_count"] = raw.set_index(["pid", "target_date"]).index.map(group_sizes).astype(int)

    label_check = ["sleep_quality", "physical_energy", "cognitive_energy", "emotional_energy"]
    conflict_keys: set[tuple[str, pd.Timestamp]] = set()
    for (pid, date), grp in raw[raw["duplicate_count"] > 1].groupby(["pid", "target_date"]):
        if grp[label_check].nunique(dropna=False).max() > 1:
            conflict_keys.add((pid, date))
    raw["label_conflict"] = [
        (pid, date) in conflict_keys for pid, date in zip(raw["pid"], raw["target_date"])
    ]
    dedup = raw.drop_duplicates(["pid", "target_date"], keep="first").copy()
    dedup = dedup.drop(columns=["_end_sort"])

    dup_groups = int((group_sizes > 1).sum())
    audit = {
        "raw_rows": int(len(raw)),
        "raw_participants": int(raw["pid"].nunique()),
        "unique_person_days": int(len(dedup)),
        "duplicate_groups": dup_groups,
        "duplicate_extra_rows": int((group_sizes - 1).clip(lower=0).sum()),
        "conflicting_duplicate_groups": int(len(conflict_keys)),
        "conflict_rows_excluded_from_main": int(dedup["label_conflict"].sum()),
        "date_range": [str(dedup["target_date"].min().date()), str(dedup["target_date"].max().date())],
        "label_counts": {
            t: {str(k): int(v) for k, v in dedup[t].value_counts(dropna=False).sort_index().items()}
            for t in TARGETS
        },
        "label_missing": {t: int(dedup[t].isna().sum()) for t in TARGETS},
        "q6_q9_missing": {
            c: int(dedup[c].isna().sum()) for c in ["q6_professional", "q6_social", "q6_physical", "q6_leisure", "q7_mental_demand", "q8_physical_demand", "q9_pace"]
        },
        "survey_start_hour_distribution": {
            str(k): int(v) for k, v in raw["start_dt"].dt.hour.value_counts().sort_index().items()
        },
    }
    keep = ["pid", "ResponseID", "start_dt", "end_dt", "target_date"] + SURVEY_VARS + [
        "complete",
        "duplicate_count",
        "label_conflict",
    ]
    return dedup[keep].reset_index(drop=True), audit


def read_sleep(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read main-sleep records.  `sleep_date` is the wake-up date."""
    sleep_dir = raw_dir / "Cleaned_Raw_Data" / "Fitbit" / "Sleep_Summary"
    frames = []
    for path in sorted(sleep_dir.glob("*.csv")):
        try:
            df = _read_csv(path)
        except Exception:
            continue
        if len(df) == 0:
            continue
        df["pid"] = path.stem
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    for col in ["local_date_time", "local_start_date_time", "local_end_date_time"]:
        raw[col] = pd.to_datetime(raw[col], errors="coerce")
    raw = raw[raw["is_main_sleep"].astype(str).str.lower().isin(["true", "1"])].copy()
    raw["sleep_date"] = raw["local_date_time"].dt.normalize()
    raw = raw.dropna(subset=["pid", "sleep_date", "local_end_date_time"])
    for col in ["efficiency", "minutes_asleep", "minutes_in_bed", "minutes_awake", "minutes_to_fall_asleep"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    # One main sleep per wake date: keep the longest one.
    raw = raw.sort_values(["pid", "sleep_date", "minutes_asleep"], ascending=[True, True, False])
    raw = raw.drop_duplicates(["pid", "sleep_date"], keep="first").copy()
    raw["end_clock"] = raw["local_end_date_time"].dt.hour * 60 + raw["local_end_date_time"].dt.minute
    raw["start_clock"] = raw["local_start_date_time"].dt.hour * 60 + raw["local_start_date_time"].dt.minute
    end_abs = raw["end_clock"] + np.where(raw["end_clock"] < raw["start_clock"], 1440, 0)
    raw["sleep_midpoint"] = ((raw["start_clock"] + end_abs) / 2.0) % 1440
    raw["sleep_available_at_0900"] = raw["end_clock"] <= 540
    keep = [
        "pid",
        "sleep_date",
        "local_start_date_time",
        "local_end_date_time",
        "efficiency",
        "minutes_asleep",
        "minutes_in_bed",
        "minutes_awake",
        "minutes_to_fall_asleep",
        "start_clock",
        "end_clock",
        "sleep_midpoint",
        "sleep_available_at_0900",
    ]
    out = raw[keep].reset_index(drop=True)
    audit = {
        "main_sleep_records": int(len(out)),
        "participants": int(out["pid"].nunique()),
        "date_range": [str(out["sleep_date"].min().date()), str(out["sleep_date"].max().date())],
        "available_at_0900": int(out["sleep_available_at_0900"].sum()),
        "available_rate": round(float(out["sleep_available_at_0900"].mean()), 4),
        "median_minutes_asleep": float(out["minutes_asleep"].median()),
        "median_efficiency": float(out["efficiency"].median()),
    }
    return out, audit


def _aggregate_steps_file(path: Path) -> pd.DataFrame:
    """Aggregate one minute-level Steps file into daily totals."""
    total_by_date: dict[str, float] = {}
    until9_by_date: dict[str, float] = {}
    reader = pd.read_csv(
        path,
        usecols=["dateTime", "value"],
        dtype={"dateTime": "string", "value": "float32"},
        chunksize=2_000_000,
    )
    for chunk in reader:
        dt = chunk["dateTime"].astype("string")
        date = dt.str.slice(0, 10)
        hour = pd.to_numeric(dt.str.slice(11, 13), errors="coerce")
        val = chunk["value"].astype("float64")
        tmp = pd.DataFrame({"date": date, "value": val, "hour": hour}).dropna(subset=["date", "value"])
        if tmp.empty:
            continue
        g = tmp.groupby("date")["value"].sum()
        for d, v in g.items():
            total_by_date[d] = total_by_date.get(d, 0.0) + float(v)
        g9 = tmp[tmp["hour"] < 9].groupby("date")["value"].sum()
        for d, v in g9.items():
            until9_by_date[d] = until9_by_date.get(d, 0.0) + float(v)
    rows = []
    for d, total in total_by_date.items():
        rows.append({"date": d, "steps_total": total, "steps_until_09": until9_by_date.get(d, 0.0)})
    return pd.DataFrame(rows)


def read_steps(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read minute-level Steps and aggregate per participant/day (cached)."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache = processed_dir / "obs_steps.csv"
    if cache.exists() and not force:
        out = pd.read_csv(cache, parse_dates=["date"])
        return out, {"cached": True, "rows": int(len(out)), "participants": int(out["pid"].nunique())}
    steps_dir = raw_dir / "Cleaned_Raw_Data" / "Fitbit" / "Steps"
    frames = []
    missing = []
    files = sorted(steps_dir.glob("*.csv"))
    for i, path in enumerate(files):
        try:
            df = _aggregate_steps_file(path)
            if len(df) == 0:
                missing.append(path.stem)
                continue
            df["pid"] = path.stem
            frames.append(df)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{path.stem}:{type(exc).__name__}")
        if (i + 1) % 20 == 0:
            print(f"  steps: {i + 1}/{len(files)} files", flush=True)
    if not frames:
        out = pd.DataFrame(columns=["pid", "date", "steps_total", "steps_until_09"])
    else:
        out = pd.concat(frames, ignore_index=True)
        out["date"] = pd.to_datetime(out["date"])
        out = out.sort_values(["pid", "date"]).reset_index(drop=True)
    out.to_csv(cache, index=False)
    audit = {
        "cached": False,
        "rows": int(len(out)),
        "participants": int(out["pid"].nunique()) if len(out) else 0,
        "date_range": [str(out["date"].min().date()), str(out["date"].max().date())] if len(out) else [],
        "missing_files": missing,
    }
    return out, audit


def read_heart_rate(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    hr_dir = raw_dir / "Cleaned_Raw_Data" / "Fitbit" / "Heart_Rate_Summary"
    frames = []
    for path in sorted(hr_dir.glob("*.csv")):
        try:
            df = _read_csv(path)
        except Exception:
            continue
        if len(df) == 0 or "heartrate_daily_restinghr" not in df.columns:
            continue
        df["pid"] = path.stem
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["local_date_time"], errors="coerce").dt.normalize()
    raw["resting_hr"] = pd.to_numeric(raw["heartrate_daily_restinghr"], errors="coerce")
    out = raw.dropna(subset=["pid", "date", "resting_hr"]).groupby(["pid", "date"], as_index=False)["resting_hr"].mean()
    audit = {
        "rows": int(len(out)),
        "participants": int(out["pid"].nunique()),
        "date_range": [str(out["date"].min().date()), str(out["date"].max().date())] if len(out) else [],
        "median_resting_hr": float(out["resting_hr"].median()) if len(out) else None,
    }
    return out, audit


def _find_col(columns: list[str], *needles: str) -> str | None:
    for col in columns:
        low = col.lower()
        if all(n.lower() in low for n in needles):
            return col
    return None


def read_weather(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read and normalise weather (F->C, inch->mm, mph->km/h)."""
    wdir = raw_dir / "Additional_Data" / "Weather"
    daily = _read_csv(wdir / "Daily_Weather.csv")
    hourly = _read_csv(wdir / "Hourly_Weather.csv")
    daily["date"] = pd.to_datetime(daily["time"], format="%m/%d/%y", errors="coerce").dt.normalize()
    hourly["time"] = pd.to_datetime(hourly["time"], errors="coerce")

    def f2c(col: str | None) -> pd.Series | None:
        return (pd.to_numeric(daily[col], errors="coerce") - 32.0) * 5.0 / 9.0 if col else None

    d = pd.DataFrame({"date": daily["date"]})
    mapping = {
        "temp_mean_c": ("temperature_2m_mean",),
        "temp_max_c": ("temperature_2m_max",),
        "temp_min_c": ("temperature_2m_min",),
        "apparent_mean_c": ("apparent_temperature_mean",),
        "apparent_max_c": ("apparent_temperature_max",),
        "apparent_min_c": ("apparent_temperature_min",),
        "precip_mm": ("precipitation_sum",),
        "rain_mm": ("rain_sum",),
        "snowfall_mm": ("snowfall_sum",),
        "wind_max_kmh": ("wind_speed_10m_max",),
        "wind_mean_kmh": ("wind_speed_10m_mean",),
        "humidity_mean": ("relative_humidity_2m_mean",),
        "cloud_mean": ("cloud_cover_mean",),
        "radiation_mj": ("shortwave_radiation_sum",),
        "weather_code_daily": ("weather_code",),
    }
    for name, needles in mapping.items():
        col = _find_col(list(daily.columns), *needles)
        if col is None:
            d[name] = np.nan
            continue
        vals = pd.to_numeric(daily[col], errors="coerce")
        if name.endswith("_c"):
            vals = (vals - 32.0) * 5.0 / 9.0
        elif name.endswith("_mm") and name not in ("snowfall_mm",):
            vals = vals * 25.4
        elif name == "snowfall_mm":
            vals = vals * 25.4
        elif name.endswith("_kmh"):
            vals = vals * 1.609344
        d[name] = vals
    d = d.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    h = pd.DataFrame({"time": hourly["time"]})
    hmapping = {
        "temp_c": ("temperature_2m",),
        "apparent_c": ("apparent_temperature",),
        "precip_mm": ("precipitation",),
        "wind_kmh": ("wind_speed_10m",),
        "humidity": ("relative_humidity_2m",),
        "cloud": ("cloud_cover",),
        "weather_code": ("weather_code",),
    }
    for name, needles in hmapping.items():
        # avoid matching e.g. 'temperature_2m' to 'temperature_2m_mean' (hourly has no mean)
        col = _find_col(list(hourly.columns), *needles)
        if col is None:
            h[name] = np.nan
            continue
        vals = pd.to_numeric(hourly[col], errors="coerce")
        if name in ("temp_c", "apparent_c"):
            vals = (vals - 32.0) * 5.0 / 9.0
        elif name == "precip_mm":
            vals = vals * 25.4
        elif name == "wind_kmh":
            vals = vals * 1.609344
        h[name] = vals
    h = h.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    audit = {
        "daily_rows": int(len(d)),
        "daily_range": [str(d["date"].min().date()), str(d["date"].max().date())],
        "hourly_rows": int(len(h)),
        "hourly_range": [str(h["time"].min()), str(h["time"].max())],
        "units": {"temperature": "degC", "precipitation": "mm", "wind": "km/h", "humidity": "%", "cloud": "%"},
        "source": "Human Rhythms Additional_Data/Weather (originally Open-Meteo; CC BY)",
    }
    return d, h, audit


def read_events(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = raw_dir / "Additional_Data" / "University_Events.csv"
    df = _read_csv(path)
    df["date"] = pd.to_datetime(df["Date (M/D/Y)"], format="%m/%d/%y", errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"]).copy()
    desc = df["Description"].astype(str)
    df["is_exam"] = desc.str.contains("Final Exam", case=False, na=False).astype(int)
    df["is_break"] = desc.str.contains("Break", case=False, na=False).astype(int)
    df["is_no_classes"] = desc.str.contains("No Classes|Canceled|Online", case=False, na=False).astype(int)
    df["is_campus_event"] = 1
    daily = (
        df.groupby("date")
        .agg(
            is_exam=("is_exam", "max"),
            is_break=("is_break", "max"),
            is_no_classes=("is_no_classes", "max"),
            is_campus_event=("is_campus_event", "max"),
            campus_event_count=("Description", "count"),
        )
        .reset_index()
    )
    audit = {
        "event_rows": int(len(df)),
        "event_days": int(len(daily)),
        "date_range": [str(daily["date"].min().date()), str(daily["date"].max().date())],
        "descriptions": {k: int(v) for k, v in desc.value_counts().items()},
    }
    return daily, audit


def read_covid(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    path = raw_dir / "Additional_Data" / "COVID_Data.csv"
    df = _read_csv(path)
    df["date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
    df["covid_cases"] = pd.to_numeric(df["New Confirmed Cases"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    daily = df[["date", "covid_cases"]].drop_duplicates("date").set_index("date")
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx).rename_axis("date").reset_index()
    daily["covid_cases_7d_avg"] = daily["covid_cases"].rolling(7, min_periods=1).mean()
    audit = {
        "rows": int(len(daily)),
        "date_range": [str(daily["date"].min().date()), str(daily["date"].max().date())],
        "note": "COVID series ends 2022-01-13; later dates are missing and handled as NaN.",
    }
    return daily, audit


def load_observations(raw_dir: Path = RAW_DIR, force_steps: bool = False) -> dict[str, Any]:
    """Load all observation tables from raw data (aggregating Steps if needed)."""
    surveys, survey_audit = read_surveys(raw_dir)
    sleep, sleep_audit = read_sleep(raw_dir)
    steps, steps_audit = read_steps(raw_dir, force=force_steps)
    hr, hr_audit = read_heart_rate(raw_dir)
    weather_daily, weather_hourly, weather_audit = read_weather(raw_dir)
    events, events_audit = read_events(raw_dir)
    covid, covid_audit = read_covid(raw_dir)
    return {
        "surveys": surveys,
        "sleep": sleep,
        "steps": steps,
        "heart_rate": hr,
        "weather_daily": weather_daily,
        "weather_hourly": weather_hourly,
        "events": events,
        "covid": covid,
        "audit": {
            "surveys": survey_audit,
            "sleep": sleep_audit,
            "steps": steps_audit,
            "heart_rate": hr_audit,
            "weather": weather_audit,
            "events": events_audit,
            "covid": covid_audit,
        },
    }


def save_observations(obs: dict[str, Any], processed_dir: Path = PROCESSED_DIR) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name in ["surveys", "sleep", "steps", "heart_rate", "weather_daily", "weather_hourly", "events", "covid"]:
        df = obs[name]
        df.to_csv(processed_dir / f"obs_{name}.csv", index=False)
    (processed_dir / "data_audit.json").write_text(
        json.dumps(obs["audit"], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_processed_observations(processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Load the canonical observation tables from data/processed."""
    date_cols = {
        "surveys": ["start_dt", "end_dt", "target_date"],
        "sleep": ["sleep_date", "local_start_date_time", "local_end_date_time"],
        "steps": ["date"],
        "heart_rate": ["date"],
        "weather_daily": ["date"],
        "weather_hourly": ["time"],
        "events": ["date"],
        "covid": ["date"],
    }
    obs: dict[str, Any] = {}
    for name, cols in date_cols.items():
        path = processed_dir / f"obs_{name}.csv"
        df = pd.read_csv(path)
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        obs[name] = df
    audit_path = processed_dir / "data_audit.json"
    obs["audit"] = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    return obs
