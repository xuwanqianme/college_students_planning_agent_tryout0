"""Participant + time split (no random person-day shuffling)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import HISTORY_FEATURES

TARGETS = ["sleep_quality", "physical_energy", "cognitive_energy"]


def assign_splits(table: pd.DataFrame, seed: int = 42, min_days: int = 30) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign participants to new-user test vs. known users, then split by date.

    - Eligible participants: >= min_days non-conflicting labelled days.
    - 20% of eligible participants (stratified by day count/label mean) are
      held out as new users; they never participate in training/tuning.
    - Remaining participants: earliest 70% of dates train, next 15% validation,
      last 15% known-user test.
    - New users are evaluated on the same late date segment; earlier rows are
      marked new_user_other and never trained on.
    - Participants with < min_days are demo_only (not in main train/test).
    """
    df = table.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    df["eligible"] = ~df["label_conflict"].fillna(False).astype(bool)
    counts = df[df["eligible"]].groupby("pid").agg(
        n_days=("target_date", "size"),
        mean_label=("sleep_quality", "mean"),
        mean_cog=("cognitive_energy", "mean"),
        mean_phy=("physical_energy", "mean"),
    )
    eligible_pids = sorted(counts[counts["n_days"] >= min_days].index.tolist())
    demo_pids = sorted(set(df["pid"]) - set(eligible_pids))

    # Stratified 20% new-user holdout: sort by day count then label mean, take every 5th.
    counts_elig = counts.loc[eligible_pids].copy()
    counts_elig["_stratum"] = counts_elig["mean_label"].rank(method="first") + counts_elig["n_days"].rank(method="first")
    ordered = counts_elig.sort_values(["_stratum", "n_days"]).index.tolist()
    new_user_pids = sorted([pid for i, pid in enumerate(ordered) if i % 5 == 4])
    known_pids = sorted(set(eligible_pids) - set(new_user_pids))

    known_rows = df[df["pid"].isin(known_pids) & df["eligible"]]
    dates = pd.DatetimeIndex(sorted(known_rows["target_date"].unique()))
    train_cut = pd.Timestamp(dates[int(np.floor(0.70 * (len(dates) - 1)))]).normalize()
    val_cut = pd.Timestamp(dates[int(np.floor(0.85 * (len(dates) - 1)))]).normalize()

    split = np.full(len(df), "demo_only", dtype=object)
    for i, (pid, date) in enumerate(zip(df["pid"], df["target_date"])):
        if pid in demo_pids:
            split[i] = "demo_only"
        elif pid in new_user_pids:
            split[i] = "new_user_test" if date > val_cut else "new_user_other"
        else:
            if date <= train_cut:
                split[i] = "train"
            elif date <= val_cut:
                split[i] = "validation"
            else:
                split[i] = "known_user_test"
    df["split"] = split
    df["is_new_user"] = df["pid"].isin(new_user_pids).astype(int)
    df["eligible"] = df["eligible"].astype(int)

    # Participants with zero late rows would have no new-user test rows; fall back to their last 15%.
    for pid in new_user_pids:
        mask = df["pid"] == pid
        if not (mask & (df["split"] == "new_user_test")).any():
            p_dates = pd.DatetimeIndex(sorted(df.loc[mask, "target_date"].unique()))
            cut = pd.Timestamp(p_dates[int(np.floor(0.85 * (len(p_dates) - 1)))]).normalize()
            df.loc[mask & (df["target_date"] > cut), "split"] = "new_user_test"

    split_counts = df["split"].value_counts().to_dict()
    per_split = {}
    for sp in ["train", "validation", "known_user_test", "new_user_test", "new_user_other", "demo_only"]:
        sub = df[df["split"] == sp]
        per_split[sp] = {
            "rows": int(len(sub)),
            "participants": int(sub["pid"].nunique()),
            "date_range": [str(sub["target_date"].min().date()), str(sub["target_date"].max().date())] if len(sub) else [],
            "label_counts": {t: int(sub[t].notna().sum()) for t in TARGETS},
        }

    info = {
        "seed": seed,
        "min_days": min_days,
        "eligible_participants": len(eligible_pids),
        "demo_only_participants": len(demo_pids),
        "new_user_participants": len(new_user_pids),
        "known_user_participants": len(known_pids),
        "new_user_pids": new_user_pids,
        "known_user_pids": known_pids,
        "demo_only_pids": demo_pids,
        "train_cut_date": str(train_cut.date()),
        "validation_cut_date": str(val_cut.date()),
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "per_split": per_split,
        "note": "Participants are split first; dates are never randomly shuffled across people. New-user rows are never used for fitting/tuning.",
    }
    return df, info


def make_cold_start(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the new-user test rows with all personal history masked."""
    sub = df[df["split"] == "new_user_test"].copy()
    sub[HISTORY_FEATURES] = np.nan
    sub["data_completeness"] = 0.0
    sub["split"] = "new_user_cold_start"
    return sub
