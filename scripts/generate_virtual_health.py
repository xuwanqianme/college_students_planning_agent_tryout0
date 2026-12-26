#!/usr/bin/env python3
"""Generate simulated health-app records for the "health app" integration demo.

This is SYNTHETIC data, not real participant data.  It is used only to simulate
the agent reading a health app (sleep, resting HR, steps, HRV, etc.) so users
can try the "模拟读取健康App" workflow.  The model is NOT trained on this file.

Output: data/virtual_health/health_records.csv
"""
from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "virtual_health"
OUT = OUT_DIR / "health_records.csv"
SEED = 20261225


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Users are the Human Rhythms participant ids (so the UI can pick any user).
    surveys = pd.read_csv(ROOT / "data" / "processed" / "obs_surveys.csv")
    users = sorted(surveys["pid"].astype(str).unique().tolist())
    dates: list[date] = []
    for start, end in [(date(2022, 4, 1), date(2022, 5, 8)), (date(2026, 12, 1), date(2026, 12, 31))]:
        d = start
        while d <= end:
            dates.append(d)
            d += timedelta(days=1)
    rng = random.Random(SEED)
    rows = []
    for pid in users:
        for d in dates:
            weekday = d.weekday()
            weekend = weekday >= 5
            for seq in (1, 2):
                sleep = rng.gauss(425 + (25 if weekend else 0), 55)
                sleep = int(max(280, min(585, round(sleep))))
                eff = rng.gauss(91 + (sleep - 420) / 25.0, 3.2)
                eff = int(max(76, min(99, round(eff))))
                in_bed = sleep + rng.randint(20, 55)
                hr = rng.gauss(60 - (sleep - 420) / 45.0 + (2 if weekday else 0), 4.2)
                hr = int(max(48, min(86, round(hr))))
                hrv = rng.gauss(55 - (hr - 58) * 1.1, 9.0)
                hrv = int(max(18, min(110, round(hrv))))
                steps_prev = rng.gauss(10500 if weekend else 7600, 3000)
                steps_prev = int(max(1200, min(23000, round(steps_prev))))
                steps_today = rng.gauss(420, 240)
                steps_today = int(max(0, min(2200, round(steps_today))))
                active = rng.gauss(35 + steps_prev / 900.0, 12)
                active = int(max(5, min(180, round(active))))
                screen = rng.gauss(360, 95)
                screen = int(max(120, min(760, round(screen))))
                rows.append(
                    {
                        "record_id": f"vh_{pid}_{d.isoformat()}_{seq}",
                        "user_id": pid,
                        "date": d.isoformat(),
                        "source": "virtual_health_app",
                        "sleep_minutes_asleep": sleep,
                        "sleep_efficiency": eff,
                        "sleep_minutes_in_bed": in_bed,
                        "resting_hr": hr,
                        "hrv_rmssd": hrv,
                        "steps_prev_day_total": steps_prev,
                        "steps_today_until_T": steps_today,
                        "active_minutes_prev_day": active,
                        "screen_minutes_prev_day": screen,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    schema = {
        "description": "Synthetic health-app records for simulation only; NOT real participant data and NOT used for model training.",
        "generator": "scripts/generate_virtual_health.py",
        "seed": SEED,
        "rows": int(len(df)),
        "users": int(df["user_id"].nunique()),
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "columns": {
            "record_id": "unique id, e.g. vh_a48_2022-04-28_1",
            "user_id": "Human Rhythms participant id (UI user)",
            "date": "record date (local)",
            "source": "always virtual_health_app",
            "sleep_minutes_asleep": "minutes asleep last night (280–585)",
            "sleep_efficiency": "percent (76–99)",
            "sleep_minutes_in_bed": "minutes in bed",
            "resting_hr": "resting heart rate bpm (48–86)",
            "hrv_rmssd": "HRV RMSSD ms (18–110; display only, not a model feature)",
            "steps_prev_day_total": "steps on previous day",
            "steps_today_until_T": "steps today before 09:00",
            "active_minutes_prev_day": "active minutes previous day (display only)",
            "screen_minutes_prev_day": "screen minutes previous day (display only)",
        },
        "how_used": "The get_health_app_data tool randomly reads a record for the current user/date; predict_state applies the supported fields as runtime overrides with source=health_app and shows conflicts with dataset Fitbit values.",
    }
    (OUT_DIR / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = f"""# Virtual Health App Data (simulated)

This folder contains **synthetic** health-app records used only to simulate the
agent reading a health app (sleep, resting heart rate, steps, HRV, etc.).

- File: `health_records.csv` ({len(df)} rows, {df['user_id'].nunique()} users, {df['date'].min()} → {df['date'].max()})
- Generator: `scripts/generate_virtual_health.py` (seed {SEED})
- Schema: `schema.json`
- **Not real participant data** and **not used to train the model**.
- The model is still the Human Rhythms-trained state model; health-app values
  are applied as runtime overrides (`source=health_app`) and conflicts with
  dataset Fitbit values are shown, not silently hidden.

## How the workflow uses it

1. User selects “模拟读取健康App” in the UI (or asks in natural language).
2. Agent calls the whitelisted tool `get_health_app_data` → randomly reads a
   record for the current user/target date (or a specified `record_id`).
3. Agent passes the returned `health_context` to `predict_state` with
   `source=health_app`.
4. `predict_state` applies sleep/HR/steps fields, records what was applied and
   any conflicts, and still returns the model's scores; the UI/logs show the
   simulated record id and source.

Manual input mode (`health_source=manual`) does the same without reading this
folder: the user enters sleep/HR/steps directly.
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote {len(df)} rows -> {OUT}")
    print("date range:", df["date"].min(), "->", df["date"].max(), "users:", df["user_id"].nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
