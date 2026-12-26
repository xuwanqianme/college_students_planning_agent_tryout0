# Virtual Health App Data (simulated)

This folder contains **synthetic** health-app records used only to simulate the
agent reading a health app (sleep, resting heart rate, steps, HRV, etc.).

- File: `health_records.csv` (22770 rows, 165 users, 2022-04-01 → 2026-12-31)
- Generator: `scripts/generate_virtual_health.py` (seed 20261225)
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
