"""Simple baselines for the three state targets (no ML packages)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_TO_Q = {
    "sleep_quality": "q2",
    "physical_energy": "q4",
    "cognitive_energy": "q3",
}


def global_median(train: pd.DataFrame, target: str) -> float:
    return float(train[target].median())


def predict_global_median(df: pd.DataFrame, target: str, median: float) -> np.ndarray:
    return np.full(len(df), median, dtype=float)


def predict_prev1(df: pd.DataFrame, target: str, median: float) -> np.ndarray:
    q = TARGET_TO_Q[target]
    return df[f"{q}_prev1"].fillna(median).to_numpy(dtype=float)


def predict_personal_median(df: pd.DataFrame, target: str, median: float) -> np.ndarray:
    q = TARGET_TO_Q[target]
    return df[f"{q}_roll7_median"].fillna(median).to_numpy(dtype=float)


def sleep_score_from_minutes(minutes: np.ndarray) -> np.ndarray:
    """Map minutes asleep to a 1-5 rule-of-thumb score (240 min -> 1, 480 -> 5)."""
    m = np.asarray(minutes, dtype=float)
    return np.clip(1.0 + 4.0 * (m - 240.0) / 240.0, 1.0, 5.0)


def predict_simple_rule(df: pd.DataFrame, target: str, median: float) -> np.ndarray:
    """0.5 * personal 7-day median + 0.5 * last-night sleep score.

    Last-night sleep is mapped from minutes asleep (if available) and falls
    back to yesterday's sleep-quality survey, then the global median.
    """
    q = TARGET_TO_Q[target]
    hist = df[f"{q}_roll7_median"].to_numpy(dtype=float)
    hist = np.where(np.isnan(hist), median, hist)
    sleep_score = sleep_score_from_minutes(df["sleep_minutes_asleep"].to_numpy(dtype=float))
    fallback = df["q2_prev1"].to_numpy(dtype=float)
    fallback = np.where(np.isnan(fallback), median, fallback)
    sleep_score = np.where(np.isnan(sleep_score), fallback, sleep_score)
    return np.clip(0.5 * hist + 0.5 * sleep_score, 1.0, 5.0)
