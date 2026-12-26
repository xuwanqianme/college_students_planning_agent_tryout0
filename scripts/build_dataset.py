#!/usr/bin/env python3
"""Build canonical observation tables, leakage-safe features and the split.

Usage:
    python scripts/build_dataset.py --force-steps
    python scripts/build_dataset.py --skip-steps
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import loaders, features  # noqa: E402
from src.data.split import assign_splits, make_cold_start  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
TARGETS = features.TARGETS


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-steps", action="store_true", help="re-aggregate raw Fitbit Steps")
    parser.add_argument("--skip-steps", action="store_true", help="do not aggregate raw Steps; reuse cache/empty")
    args = parser.parse_args()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    print("1/4 loading observations ...", flush=True)
    if args.skip_steps:
        obs = loaders.load_observations(force_steps=False)
        # Avoid re-aggregating partial raw Steps: reuse cache if it exists.
        cache = PROCESSED / "obs_steps.csv"
        if cache.exists():
            obs["steps"] = pd.read_csv(cache, parse_dates=["date"])
        else:
            obs["steps"] = pd.DataFrame(columns=["pid", "date", "steps_total", "steps_until_09"])
        obs["audit"]["steps"] = {
            "cached": True,
            "rows": int(len(obs["steps"])),
            "participants": int(obs["steps"]["pid"].nunique()) if len(obs["steps"]) else 0,
        }
    else:
        obs = loaders.load_observations(force_steps=args.force_steps)

    print("2/4 saving canonical observation tables ...", flush=True)
    loaders.save_observations(obs, PROCESSED)

    print("3/4 building features ...", flush=True)
    table = features.build_feature_table(obs, PROCESSED)
    features.save_feature_schema(PROCESSED / "feature_schema.json")

    print("4/4 assigning splits and writing audit ...", flush=True)
    table, split_info = assign_splits(table, seed=42, min_days=30)
    table.to_csv(PROCESSED / "person_day.csv", index=False)
    (PROCESSED / "split.json").write_text(json.dumps(split_info, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- audit ----------------
    audit = {
        "dataset": "Human Rhythms Dataset (Zhao et al., IMWUT 2025, DOI 10.1145/3770698)",
        "source_repo": "https://github.com/HAI-lab-UVA/Human-Rhythms-Dataset",
        "built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "raw": obs["audit"],
        "feature_table": {
            "rows": int(len(table)),
            "participants": int(table["pid"].nunique()),
            "n_features": len(features.FEATURE_NAMES),
            "date_range": [str(table["target_date"].min().date()), str(table["target_date"].max().date())],
            "feature_missing_rate": {
                k: round(float(v), 4) for k, v in table[features.FEATURE_NAMES].isna().mean().items()
            },
            "leakage_rules": [
                "D survey labels are never features; survey features use only dates < D.",
                "Only main sleep ending on D at or before 09:00 is used as the current-night feature.",
                "Steps on D are counted only before 09:00; D-1 totals are used for previous day.",
                "D full-day weather is not used; D-1 daily + D 09:00 hourly only.",
                "Campus events on D are allowed because they are known in advance.",
                "COVID indicators use D-1 and a 7-day average up to D-1.",
            ],
        },
        "split": split_info,
    }
    (PROCESSED / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown audit
    lines = []
    lines.append("# Data Audit — Human Rhythms (day-level state prediction)\n")
    lines.append(f"- Built at: {audit['built_at']}")
    lines.append("- Source: Human Rhythms Dataset, HAI Lab, University of Virginia (Zhao et al., IMWUT 2025).")
    lines.append("- Labels: daily survey Q2 sleep quality, Q3 cognitive energy, Q4 physical energy (1–5).")
    lines.append("- Prediction time: 09:00 local time on target day D; no D-day survey labels or full-day future data are used.\n")
    lines.append("## Raw data audit\n")
    s = obs["audit"]["surveys"]
    lines.append(f"- Survey rows: {s['raw_rows']} raw → {s['unique_person_days']} unique person-days, {s['raw_participants']} participants.")
    lines.append(f"- Duplicate groups: {s['duplicate_groups']} ({s['duplicate_extra_rows']} extra rows); conflicting-label groups excluded from main training: {s['conflicting_duplicate_groups']}.")
    lines.append(f"- Survey date range: {s['date_range'][0]} → {s['date_range'][1]}.")
    sl = obs["audit"]["sleep"]
    lines.append(f"- Sleep: {sl['main_sleep_records']} main-sleep nights, {sl['participants']} participants; {sl['available_at_0900']} nights ended by 09:00 ({sl['available_rate']:.1%}).")
    st = obs["audit"]["steps"]
    lines.append(f"- Steps: {st.get('rows', 0)} participant-days aggregated from minute-level Fitbit Steps ({st.get('participants', 0)} participants).")
    hr = obs["audit"]["heart_rate"]
    lines.append(f"- Resting heart rate: {hr['rows']} participant-days, {hr['participants']} participants.")
    w = obs["audit"]["weather"]
    lines.append(f"- Weather: daily {w['daily_rows']} days ({w['daily_range'][0]} → {w['daily_range'][1]}); hourly {w['hourly_rows']} hours; units converted to °C, mm, km/h.")
    ev = obs["audit"]["events"]
    lines.append(f"- Campus events: {ev['event_rows']} rows / {ev['event_days']} days; exams, breaks and other events are known in advance.")
    cv = obs["audit"]["covid"]
    lines.append(f"- COVID lag series: {cv['rows']} days ({cv['date_range'][0]} → {cv['date_range'][1]}); later dates are NaN (no back-filling).\n")
    lines.append("## Label distribution (deduplicated, non-conflicting rows)\n")
    lines.append("| Target | N | Mean | SD | 1 | 2 | 3 | 4 | 5 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for t in TARGETS:
        v = table.loc[table["eligible"] == 1, t].dropna()
        counts = [int((v == i).sum()) for i in range(1, 6)]
        lines.append(f"| {t} | {len(v)} | {v.mean():.3f} | {v.std():.3f} | " + " | ".join(map(str, counts)) + " |")
    lines.append("\n## Split\n")
    lines.append(f"- Seed: {split_info['seed']}; eligible participants (≥30 days): {split_info['eligible_participants']}; new-user holdout: {split_info['new_user_participants']}; known users: {split_info['known_user_participants']}; demo-only: {split_info['demo_only_participants']}.")
    lines.append(f"- Date boundaries (known users): train ≤ {split_info['train_cut_date']}; validation ≤ {split_info['validation_cut_date']}; known-user test after that.")
    lines.append("- Participants are split before dates; no random person-day shuffling. New-user rows are never used for fitting or tuning.\n")
    lines.append("| Split | Rows | Participants | Date range |")
    lines.append("|---|---|---|---|")
    for sp, info in split_info["per_split"].items():
        lines.append(f"| {sp} | {info['rows']} | {info['participants']} | {info['date_range'][0] if info['date_range'] else '-'} → {info['date_range'][1] if info['date_range'] else '-'} |")
    lines.append("\n## Feature groups\n")
    lines.append("| Group | Count |")
    lines.append("|---|---|")
    groups = {}
    for _, g, _ in features.FEATURE_SPECS:
        groups[g] = groups.get(g, 0) + 1
    for g, c in groups.items():
        lines.append(f"| {g} | {c} |")
    lines.append("\n## Leakage controls\n")
    for rule in audit["feature_table"].get("leakage_rules", []):
        lines.append(f"- {rule}")
    lines.append("\n## Known limitations\n")
    lines.append("- Fitbit Steps coverage depends on the downloaded per-participant files; missing days stay NaN (never filled with 0).")
    lines.append("- AWARE screen/call/activity-recognition features are not included in this build (raw files are large); this is documented as a gap, not hidden.")
    lines.append("- COVID series ends 2022-01-13; no future back-fill is performed.")
    lines.append("- Labels are self-reported 1–5 survey answers, not clinical measurements.")
    (PROCESSED / "data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("done:", PROCESSED / "person_day.csv")
    print("rows", len(table), "participants", table["pid"].nunique())
    print("split counts", split_info["split_counts"])
    print("new-user pids", len(split_info["new_user_pids"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
