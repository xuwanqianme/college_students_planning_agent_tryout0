"""Evaluation metrics implemented with numpy/pandas only."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_float(x: Any) -> float | None:
    try:
        v = float(x)
        return None if np.isnan(v) else v
    except Exception:  # noqa: BLE001
        return None


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks, equivalent to scipy.stats.rankdata(method='average')."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() < 3:
        return None
    rt = rankdata(y_true[mask])
    rp = rankdata(y_pred[mask])
    rt = rt - rt.mean()
    rp = rp - rp.mean()
    denom = float(np.sqrt((rt * rt).sum() * (rp * rp).sum()))
    if denom == 0.0:
        return None
    return _safe_float((rt * rp).sum() / denom)


def evaluate_predictions(
    df: pd.DataFrame,
    target: str,
    pred_col: str,
    actual_col: str | None = None,
    pid_col: str = "pid",
    interval: tuple[str, str] | None = None,
) -> dict[str, Any]:
    actual_col = actual_col or target
    sub = df[[pid_col, actual_col, pred_col] + (list(interval) if interval else [])].dropna(
        subset=[actual_col, pred_col]
    )
    if sub.empty:
        return {"n": 0, "n_persons": 0}
    y = sub[actual_col].astype(float).to_numpy()
    p = sub[pred_col].astype(float).to_numpy()
    abs_err = np.abs(y - p)
    person = sub.assign(_ae=abs_err).groupby(pid_col)["_ae"].mean()
    low_true = y <= 2
    low_pred = p <= 2
    tp = int((low_true & low_pred).sum())
    fp = int((~low_true & low_pred).sum())
    fn = int((low_true & ~low_pred).sum())
    out: dict[str, Any] = {
        "n": int(len(sub)),
        "n_persons": int(sub[pid_col].nunique()),
        "per_person_mae": _safe_float(person.mean()),
        "per_person_mae_std": _safe_float(person.std(ddof=1)) if len(person) > 1 else 0.0,
        "per_day_mae": _safe_float(np.mean(abs_err)),
        "rmse": _safe_float(rmse(y, p)),
        "hit_pm1": _safe_float(np.mean(abs_err <= 1.0)),
        "low_score_recall": _safe_float(tp / (tp + fn)) if (tp + fn) else None,
        "low_score_precision": _safe_float(tp / (tp + fp)) if (tp + fp) else None,
        "low_score_support": int(low_true.sum()),
        "spearman": spearman(y, p),
        "mean_pred": _safe_float(p.mean()),
        "mean_actual": _safe_float(y.mean()),
    }
    if interval:
        lo, hi = interval
        cov = sub[[lo, hi]].notna().all(axis=1)
        if cov.any():
            covered = (y >= sub[lo].to_numpy()) & (y <= sub[hi].to_numpy())
            out["interval_coverage"] = _safe_float(np.mean(covered[cov]))
            out["interval_width_mean"] = _safe_float(
                np.mean((sub[hi] - sub[lo]).to_numpy()[cov])
            )
        else:
            out["interval_coverage"] = None
            out["interval_width_mean"] = None
    return out


def format_metric(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)
