"""Train, select and evaluate the hand-written state models.

Selection uses only the official validation split (22 participants).  The test
splits are evaluated once, after the models and fallbacks have been selected.

Model families considered per target
------------------------------------
* hand-written weighted ridge regression;
* hand-written histogram gradient-boosted trees (squared or Huber loss,
  optional recency sample weighting);
* a hybrid of the GBDT ensemble with the personal 14-day median (shrinkage);
* a pure personal-history baseline (7-day / 14-day median, optionally shrunk
  toward the training global median).  Pure baselines are reported for
  comparison but are never selected as the warm predictor: the project requires
  the self-built classical model to be actually used by the agent tool.

A hybrid replaces pure GBDT only when it improves validation per-person MAE by
more than ``HYBRID_MARGIN``.  The ML candidate (ridge / GBDT / hybrid) is
always used for warm predictions, and the gap to the pure personal baseline is
reported honestly.  Cold-start rows (no usable personal history) use a separate
per-target fallback: the training global median is kept unless a context-only
model beats it by more than ``COLD_MARGIN`` on the history-masked validation
split.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.features import COLD_START_KEEP, FEATURE_NAMES, FEATURE_SPECS, HISTORY_FEATURES

from . import baselines as bl
from .inference import FEATURE_CN, KEY_FEATURES, predict_batch
from .linear import RidgeRegressor
from .metrics import evaluate_predictions, format_metric
from .preprocess import RidgePreprocessor
from .tree import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
TARGETS = ["sleep_quality", "physical_energy", "cognitive_energy"]
TARGET_CN = {"sleep_quality": "睡眠质量", "physical_energy": "体力精力", "cognitive_energy": "认知精力"}
Q_COL = {"sleep_quality": "q2", "physical_energy": "q4", "cognitive_energy": "q3"}
SEEDS = [42, 2024, 7]
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]

# GBDT candidates evaluated on validation (seed 42); the best config is then
# refit with all SEEDS and averaged.  ``weight_decay`` is an optional
# exponential recency weight (per year) handled by the trainer.
GBDT_CONFIGS = [
    {
        "max_depth": 3,
        "learning_rate": 0.05,
        "n_estimators": 300,
        "min_samples_leaf": 30,
        "min_samples_split": 60,
        "l2": 2.0,
        "subsample": 0.85,
        "max_features": 0.7,
        "n_iter_no_change": 20,
        "tol": 1e-4,
    },
    {
        "max_depth": 4,
        "learning_rate": 0.04,
        "n_estimators": 350,
        "min_samples_leaf": 40,
        "min_samples_split": 80,
        "l2": 5.0,
        "subsample": 0.85,
        "max_features": 0.6,
        "n_iter_no_change": 20,
        "tol": 1e-4,
    },
    {
        "max_depth": 3,
        "learning_rate": 0.08,
        "n_estimators": 200,
        "min_samples_leaf": 50,
        "min_samples_split": 100,
        "l2": 5.0,
        "subsample": 0.8,
        "max_features": 0.7,
        "n_iter_no_change": 20,
        "tol": 1e-4,
    },
    {
        "max_depth": 4,
        "learning_rate": 0.06,
        "n_estimators": 250,
        "min_samples_leaf": 25,
        "min_samples_split": 50,
        "l2": 1.0,
        "subsample": 0.9,
        "max_features": 0.65,
        "n_iter_no_change": 20,
        "tol": 1e-4,
    },
    {
        # Huber loss with delta 1.5 (robust to 3-point errors); best physical
        # config on validation and internal temporal holdout in development.
        "max_depth": 4,
        "learning_rate": 0.06,
        "n_estimators": 250,
        "min_samples_leaf": 25,
        "min_samples_split": 50,
        "l2": 1.0,
        "subsample": 0.9,
        "max_features": 0.65,
        "n_iter_no_change": 20,
        "tol": 1e-4,
        "loss": "huber",
        "huber_delta": 1.5,
    },
    {
        # Squared loss with mild recency weighting (per-year decay 2.0); best
        # cognitive config on validation and internal temporal holdout.
        "max_depth": 3,
        "learning_rate": 0.05,
        "n_estimators": 300,
        "min_samples_leaf": 30,
        "min_samples_split": 60,
        "l2": 2.0,
        "subsample": 0.85,
        "max_features": 0.7,
        "n_iter_no_change": 20,
        "tol": 1e-4,
        "weight_decay": 2.0,
    },
]

COLD_GBDT_CONFIG = {
    "max_depth": 2,
    "learning_rate": 0.03,
    "n_estimators": 300,
    "min_samples_leaf": 100,
    "min_samples_split": 200,
    "l2": 10.0,
    "subsample": 0.8,
    "max_features": 0.8,
    "n_iter_no_change": 20,
    "tol": 1e-4,
}

# Hybrid weights on the ML model; the remainder is the personal 14-day median.
HYBRID_WEIGHTS = [0.85, 0.90, 0.95]
HYBRID_MARGIN = 0.001
GBDT_MARGIN = 0.005
COLD_MARGIN = 0.01
BASELINE_KINDS = ["r7", "r14", "r7s", "r14s"]


def _weights(df: pd.DataFrame, decay: float = 0.0) -> np.ndarray:
    """Person-balanced sample weights, optionally with exponential recency."""
    n_days = df.groupby("pid")["pid"].transform("size").to_numpy(dtype=float)
    w = 1.0 / n_days
    if decay and decay > 0:
        ref = df["target_date"].max()
        days = (ref - df["target_date"]).dt.days.to_numpy(dtype=float)
        w = w * np.exp(-float(decay) * days / 365.0)
    return w / np.mean(w)


def _X(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    return df[names].to_numpy(dtype=float)


def _eval_val(df: pd.DataFrame, target: str, pred: np.ndarray) -> dict[str, Any]:
    tmp = df[["pid", target]].copy()
    tmp["pred"] = np.clip(pred, 1.0, 5.0)
    return evaluate_predictions(tmp, target, "pred")


def _eval_split(df: pd.DataFrame, target: str, pred: np.ndarray, interval: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    tmp = df[["pid", target]].copy()
    tmp["pred"] = np.clip(pred, 1.0, 5.0)
    if interval is not None:
        tmp["pred_lo"] = np.clip(interval[0], 1.0, 5.0)
        tmp["pred_hi"] = np.clip(interval[1], 1.0, 5.0)
    return evaluate_predictions(tmp, target, "pred", interval=("pred_lo", "pred_hi") if interval is not None else None)


def _predict_ridge(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Z = bundle["preprocessor"].transform(X)
    return bundle["model"].predict(Z)


def _predict_gbdt(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    preds = np.mean([m.predict(X) for m in bundle["ensemble"]], axis=0)
    return preds


def _predict_bundle(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    if bundle["type"] == "ridge":
        return _predict_ridge(bundle, X)
    return _predict_gbdt(bundle, X)


def _baseline_values(df: pd.DataFrame, target: str, median: float, kind: str) -> np.ndarray:
    """Personal-history baseline candidates (computed from existing features)."""
    q = Q_COL[target]
    if kind == "global":
        return np.full(len(df), float(median), dtype=float)
    r7 = df[f"{q}_roll7_median"].to_numpy(dtype=float)
    r14 = df[f"{q}_roll14_median"].to_numpy(dtype=float)
    r7 = np.where(np.isnan(r7), median, r7)
    r14 = np.where(np.isnan(r14), median, r14)
    if kind == "r7":
        return r7
    if kind == "r14":
        return r14
    if kind == "r7s":
        return 0.7 * r7 + 0.3 * median
    if kind == "r14s":
        return 0.8 * r14 + 0.2 * median
    raise ValueError(f"unknown baseline kind: {kind!r}")


def _baseline_spec(kind: str, target: str, median: float) -> dict[str, Any]:
    """Artifact baseline component for a personal-history baseline kind."""
    q = Q_COL[target]
    if kind == "r7":
        return {"kind": "personal_median", "feature": f"{q}_roll7_median", "fallback": float(median)}
    if kind == "r14":
        return {"kind": "personal_median", "feature": f"{q}_roll14_median", "fallback": float(median)}
    if kind == "r7s":
        return {"kind": "shrunk_personal_median", "feature": f"{q}_roll7_median", "alpha": 0.7, "fallback": float(median)}
    if kind == "r14s":
        return {"kind": "shrunk_personal_median", "feature": f"{q}_roll14_median", "alpha": 0.8, "fallback": float(median)}
    if kind == "global":
        return {"kind": "global_median", "value": float(median)}
    raise ValueError(f"unknown baseline kind: {kind!r}")


def _personal_baseline_spec(kind: str, target: str, median: float, val_pred: np.ndarray, val: pd.DataFrame) -> dict[str, Any]:
    baseline = _baseline_spec(kind, target, median)
    feature = baseline.get("feature", "global_median")
    return {
        "type": "personal_baseline",
        "baseline": baseline,
        "config": {"baseline": f"personal_{kind}"},
        "feature_importance": {feature: 1.0},
        "val_metrics": _eval_val(val, target, val_pred),
        "val_pred": val_pred,
        "seed_metrics": [],
        "seeds": [],
    }


def fit_ridge(train: pd.DataFrame, val: pd.DataFrame, target: str, names: list[str], alphas: list[float] | None = None) -> dict[str, Any]:
    alphas = list(RIDGE_ALPHAS if alphas is None else alphas)
    Xtr, ytr, wtr = _X(train, names), train[target].to_numpy(dtype=float), _weights(train)
    Xv, yv = _X(val, names), val[target].to_numpy(dtype=float)
    candidates = []
    for alpha in alphas:
        pre = RidgePreprocessor().fit(Xtr, names, wtr)
        model = RidgeRegressor(alpha=alpha).fit(pre.transform(Xtr), ytr, wtr)
        pred = _predict_ridge({"preprocessor": pre, "model": model}, Xv)
        m = _eval_val(val, target, pred)
        candidates.append({"alpha": alpha, "preprocessor": pre, "model": model, "val_metrics": m, "val_pred": pred})
    best = min(candidates, key=lambda c: c["val_metrics"]["per_person_mae"])
    imp = {}
    for name, coef in zip(best["preprocessor"].expanded_names_, best["model"].coef_):
        imp[name] = float(abs(coef))
    return {
        "type": "ridge",
        "alpha": best["alpha"],
        "preprocessor": best["preprocessor"],
        "model": best["model"],
        "val_metrics": best["val_metrics"],
        "val_pred": best["val_pred"],
        "feature_importance": dict(sorted(imp.items(), key=lambda t: -t[1])),
        "candidates": [{"alpha": c["alpha"], "val_metrics": c["val_metrics"]} for c in candidates],
        "seeds": [],
        "config": {"alpha": best["alpha"]},
    }


def _fit_gbdt_once(train: pd.DataFrame, val: pd.DataFrame, target: str, names: list[str], config: dict[str, Any], seed: int) -> tuple[GradientBoostingRegressor, np.ndarray]:
    cfg = dict(config)
    decay = float(cfg.pop("weight_decay", 0.0))
    Xtr, ytr, wtr = _X(train, names), train[target].to_numpy(dtype=float), _weights(train, decay)
    Xv, yv = _X(val, names), val[target].to_numpy(dtype=float)
    model = GradientBoostingRegressor(**cfg, random_state=seed).fit(Xtr, ytr, wtr, X_val=Xv, y_val=yv)
    return model, model.predict(Xv)


def fit_gbdt(train: pd.DataFrame, val: pd.DataFrame, target: str, names: list[str], configs: list[dict[str, Any]] | None = None, seeds: list[int] | None = None) -> dict[str, Any]:
    configs = list(GBDT_CONFIGS if configs is None else configs)
    seeds = list(SEEDS if seeds is None else seeds)
    if not configs:
        raise ValueError("at least one GBDT config is required")
    if not seeds:
        raise ValueError("at least one seed is required")
    candidates = []
    for i, cfg in enumerate(configs):
        model, val_pred = _fit_gbdt_once(train, val, target, names, cfg, seeds[0])
        m = _eval_val(val, target, val_pred)
        candidates.append({"config": cfg, "val_metrics": m, "best_iteration": model.best_iteration_, "val_pred": val_pred, "model": model})
    best_cfg = min(candidates, key=lambda c: c["val_metrics"]["per_person_mae"])
    cfg = best_cfg["config"]
    models, preds, seed_metrics = [], [], []
    for seed in seeds:
        m, p = _fit_gbdt_once(train, val, target, names, cfg, seed)
        models.append(m)
        preds.append(np.clip(p, 1.0, 5.0))
        sm = _eval_val(val, target, p)
        sm["seed"] = seed
        sm["best_iteration"] = m.best_iteration_
        seed_metrics.append(sm)
    ens_pred = np.mean(preds, axis=0)
    val_metrics = _eval_val(val, target, ens_pred)
    imp = np.mean([m.feature_importances_ for m in models], axis=0)
    feature_importance = {n: float(v) for n, v in sorted(zip(names, imp), key=lambda t: -t[1])}
    return {
        "type": "gbdt",
        "config": cfg,
        "ensemble": models,
        "val_metrics": val_metrics,
        "val_pred": ens_pred,
        "feature_importance": feature_importance,
        "candidates": [{"config": c["config"], "val_metrics": c["val_metrics"], "best_iteration": c["best_iteration"]} for c in candidates],
        "seeds": seeds,
        "seed_metrics": seed_metrics,
        "seed_val_preds": preds,
    }


def _fit_cold_start(
    train: pd.DataFrame,
    val: pd.DataFrame,
    target: str,
    median: float,
    cold_config: dict[str, Any] | None = None,
    cold_margin: float = COLD_MARGIN,
    seed: int = SEEDS[0],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate cold-start fallbacks on history-masked validation.

    Returns ``(selected_cold_spec, candidates_summary)``.  The training global
    median is the default; a context-only model replaces it only if it improves
    history-masked validation ppMAE by more than ``COLD_MARGIN``.
    """
    cold_val = val.copy()
    cold_val[HISTORY_FEATURES] = np.nan
    cold_val["data_completeness"] = 0.0
    ytr = train[target].to_numpy(dtype=float)
    yv = cold_val[target].to_numpy(dtype=float)
    wtr = _weights(train)
    Xtr = train[COLD_START_KEEP].to_numpy(dtype=float)
    Xv = cold_val[COLD_START_KEEP].to_numpy(dtype=float)

    candidates: dict[str, dict[str, Any]] = {}
    med_pred = np.full(len(cold_val), float(median), dtype=float)
    candidates["global_median"] = {
        "type": "global_median",
        "value": float(median),
        "val_pred": med_pred,
        "val_metrics": _eval_val(cold_val, target, med_pred),
    }

    cfg = dict(COLD_GBDT_CONFIG if cold_config is None else cold_config)
    gb = GradientBoostingRegressor(**cfg, random_state=int(seed)).fit(Xtr, ytr, wtr, X_val=Xv, y_val=yv)
    gb_pred = gb.predict(Xv)
    candidates["cold_gbdt"] = {
        "type": "gbdt",
        "config": cfg,
        "ensemble": [gb],
        "feature_names": list(COLD_START_KEEP),
        "val_pred": gb_pred,
        "val_metrics": _eval_val(cold_val, target, gb_pred),
        "feature_importance": {n: float(v) for n, v in sorted(zip(COLD_START_KEEP, gb.feature_importances_), key=lambda t: -t[1])},
    }

    best_ridge = None
    for alpha in [1.0, 10.0, 100.0]:
        pre = RidgePreprocessor().fit(Xtr, COLD_START_KEEP, wtr)
        rm = RidgeRegressor(alpha=alpha).fit(pre.transform(Xtr), ytr, wtr)
        rp = rm.predict(pre.transform(Xv))
        rm_metrics = _eval_val(cold_val, target, rp)
        if best_ridge is None or rm_metrics["per_person_mae"] < best_ridge["val_metrics"]["per_person_mae"]:
            imp = {n: float(abs(c)) for n, c in zip(pre.expanded_names_, rm.coef_)}
            best_ridge = {
                "type": "ridge",
                "config": {"alpha": alpha},
                "preprocessor": pre,
                "model": rm,
                "feature_names": list(COLD_START_KEEP),
                "val_pred": rp,
                "val_metrics": rm_metrics,
                "feature_importance": dict(sorted(imp.items(), key=lambda t: -t[1])),
            }
    candidates["cold_ridge"] = best_ridge

    best_name = min(candidates, key=lambda k: candidates[k]["val_metrics"]["per_person_mae"])
    if (
        best_name != "global_median"
        and candidates[best_name]["val_metrics"]["per_person_mae"] + cold_margin
        < candidates["global_median"]["val_metrics"]["per_person_mae"]
    ):
        chosen = best_name
    else:
        chosen = "global_median"

    c = candidates[chosen]
    cold_spec: dict[str, Any] = {
        "type": c["type"],
        "val_metrics": c["val_metrics"],
        "val_pred": c["val_pred"],
        "val_ok": bool(c["val_metrics"].get("per_person_mae", 99) <= 1.5),
    }
    if c["type"] == "global_median":
        cold_spec["value"] = float(c["value"])
        cold_spec["feature_importance"] = {"global_median": 1.0}
    else:
        cold_spec["config"] = c.get("config", {})
        cold_spec["feature_names"] = c.get("feature_names", list(COLD_START_KEEP))
        cold_spec["feature_importance"] = c.get("feature_importance", {})
        if c["type"] == "gbdt":
            cold_spec["ensemble"] = c["ensemble"]
        else:
            cold_spec["preprocessor"] = c["preprocessor"]
            cold_spec["model"] = c["model"]

    summary = {
        "selected": chosen,
        "candidates": {
            k: {"type": v["type"], "validation": v["val_metrics"], "config": v.get("config", {}), "value": v.get("value")}
            for k, v in candidates.items()
        },
    }
    return cold_spec, summary


def _baseline_predictions(df: pd.DataFrame, target: str, median: float) -> dict[str, np.ndarray]:
    return {
        "global_median": bl.predict_global_median(df, target, median),
        "prev1": bl.predict_prev1(df, target, median),
        "personal_7d_median": bl.predict_personal_median(df, target, median),
        "simple_rule": bl.predict_simple_rule(df, target, median),
    }


def train_and_evaluate(
    processed_dir: Path = PROCESSED,
    models_dir: Path = MODELS,
    make_plots: bool = False,
    gbdt_configs: list[dict[str, Any]] | None = None,
    hybrid_weights: list[float] | None = None,
    seeds: list[int] | None = None,
    ridge_alphas: list[float] | None = None,
    cold_gbdt_config: dict[str, Any] | None = None,
    gbdt_margin: float | None = None,
    hybrid_margin: float | None = None,
    cold_margin: float | None = None,
    validation_only: bool = False,
    run_label: str | None = None,
) -> dict[str, Any]:
    """Train, select and evaluate the models.

    All hyperparameters default to the final v2 configuration.  Passing the
    optional arguments (or using ``scripts/train.py --config``) lets the user
    run exploratory configurations without editing source code.  With
    ``validation_only=True`` the test splits are not touched at all, which is
    the recommended mode for hyperparameter exploration; run once without it
    for the final test evaluation.
    """
    t0 = time.time()
    gbdt_configs = list(GBDT_CONFIGS if gbdt_configs is None else gbdt_configs)
    hybrid_weights = list(HYBRID_WEIGHTS if hybrid_weights is None else hybrid_weights)
    seeds = list(SEEDS if seeds is None else seeds)
    ridge_alphas = list(RIDGE_ALPHAS if ridge_alphas is None else ridge_alphas)
    cold_gbdt_config = dict(COLD_GBDT_CONFIG if cold_gbdt_config is None else cold_gbdt_config)
    gbdt_margin = float(GBDT_MARGIN if gbdt_margin is None else gbdt_margin)
    hybrid_margin = float(HYBRID_MARGIN if hybrid_margin is None else hybrid_margin)
    cold_margin = float(COLD_MARGIN if cold_margin is None else cold_margin)
    if not gbdt_configs:
        raise ValueError("gbdt_configs must contain at least one config")
    if not hybrid_weights:
        raise ValueError("hybrid_weights must contain at least one weight")
    if not seeds:
        raise ValueError("seeds must contain at least one seed")
    if not ridge_alphas:
        raise ValueError("ridge_alphas must contain at least one alpha")
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "plots").mkdir(exist_ok=True)
    table = pd.read_csv(processed_dir / "person_day.csv")
    table["target_date"] = pd.to_datetime(table["target_date"])
    feature_names = list(FEATURE_NAMES)

    train = table[table["split"] == "train"].copy()
    val = table[table["split"] == "validation"].copy()
    known_test = table[table["split"] == "known_user_test"].copy()
    new_test = table[table["split"] == "new_user_test"].copy()
    cold_test = new_test.copy()
    cold_test[HISTORY_FEATURES] = np.nan
    cold_test["data_completeness"] = 0.0
    cold_test["split"] = "new_user_cold_start"

    print(f"train={len(train)} val={len(val)} known_test={len(known_test)} new_test={len(new_test)} cold={len(cold_test)}", flush=True)
    if validation_only:
        print("validation_only=True: test splits will NOT be evaluated", flush=True)
    selection_rule = (
        "Validation per-person MAE. ML candidate: GBDT (or GBDT+personal-baseline hybrid) "
        f"must beat ridge by >{gbdt_margin:.3f}; hybrid must beat pure GBDT by >{hybrid_margin:.3f}. "
        "The ML candidate is always used for warm predictions (pure personal baselines are reported "
        "for comparison only, because the project requires the self-built model to be called by the tool). "
        f"Cold start: training global median is kept unless a context-only model beats it by >{cold_margin:.3f} "
        "on history-masked validation. Test splits evaluated once for the selected model/fallback."
    )
    results: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "run_label": run_label,
        "evaluation_mode": "validation_only" if validation_only else "full_test",
        "targets": {},
        "seeds": seeds,
        "selection_rule": selection_rule,
        "selection_margins": {
            "gbdt_over_ridge": gbdt_margin,
            "hybrid_over_gbdt": hybrid_margin,
            "cold_model_over_global_median": cold_margin,
            "hybrid_weights": hybrid_weights,
            "pure_personal_baseline_selectable": False,
        },
        "data": {
            "train_rows": int(len(train)),
            "validation_rows": int(len(val)),
            "known_user_test_rows": int(len(known_test)),
            "new_user_with_history_rows": int(len(new_test)),
            "new_user_cold_start_rows": int(len(cold_test)),
            "participants": {
                "train": int(train["pid"].nunique()),
                "validation": int(val["pid"].nunique()),
                "known_user_test": int(known_test["pid"].nunique()),
                "new_user_test": int(new_test["pid"].nunique()),
            },
        },
    }
    artifact: dict[str, Any] = {
        "version": "state_model_v2",
        "created_at": results["generated_at"],
        "run_label": run_label,
        "targets": TARGETS,
        "feature_names": feature_names,
        "feature_groups": {},
        "models": {},
        "training": {
            "seeds": seeds,
            "ridge_alphas": ridge_alphas,
            "gbdt_configs": gbdt_configs,
            "hybrid_weights": hybrid_weights,
            "sample_weight": "1 / number of training days of the participant; optional exponential recency decay per year",
            "selection_rule": selection_rule,
            "selection_margins": results["selection_margins"],
            "cold_start": {
                "features": list(COLD_START_KEEP),
                "gbdt_config": cold_gbdt_config,
                "fallback": "training global median unless a context-only model beats it on history-masked validation",
            },
        },
        "data_source": "Human Rhythms Dataset (HAI Lab, UVA); see data/processed/data_audit.md",
    }
    for _, g, _ in FEATURE_SPECS:
        artifact["feature_groups"].setdefault(g, 0)
        artifact["feature_groups"][g] += 1

    all_pred_rows: list[pd.DataFrame] = []
    imp_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    main_specs: dict[str, dict[str, Any]] = {}
    cold_specs: dict[str, dict[str, Any]] = {}

    for target in TARGETS:
        print(f"\n=== {target} ===", flush=True)
        tr = train[train[target].notna()].copy()
        va = val[val[target].notna()].copy()
        median = bl.global_median(tr, target)

        # Validation baselines and personal-history baseline candidates.
        val_baselines = {}
        for name, pred in _baseline_predictions(va, target, median).items():
            val_baselines[name] = _eval_val(va, target, pred)
        personal: dict[str, dict[str, Any]] = {}
        for kind in BASELINE_KINDS:
            p = _baseline_values(va, target, median, kind)
            personal[kind] = {"val_metrics": _eval_val(va, target, p), "val_pred": p}
        personal_best_kind = min(personal, key=lambda k: personal[k]["val_metrics"]["per_person_mae"])

        print("  fitting ridge ...", flush=True)
        ridge = fit_ridge(tr, va, target, feature_names, alphas=ridge_alphas)
        print(f"    ridge alpha={ridge['alpha']} val ppMAE={ridge['val_metrics']['per_person_mae']:.4f}", flush=True)
        print("  fitting gbdt configs ...", flush=True)
        gbdt = fit_gbdt(tr, va, target, feature_names, configs=gbdt_configs, seeds=seeds)
        print(f"    gbdt val ppMAE={gbdt['val_metrics']['per_person_mae']:.4f} best_iter={[m.best_iteration_ for m in gbdt['ensemble']]}", flush=True)

        # Hybrid: GBDT + personal 14-day median; weight selected on validation.
        r14_val = personal["r14"]["val_pred"]
        hybrid_candidates = []
        for w in hybrid_weights:
            p = w * gbdt["val_pred"] + (1.0 - w) * r14_val
            hybrid_candidates.append({"weight": w, "baseline": "r14", "val_metrics": _eval_val(va, target, p), "val_pred": p})
        best_hybrid = min(hybrid_candidates, key=lambda h: h["val_metrics"]["per_person_mae"])
        if best_hybrid["val_metrics"]["per_person_mae"] + hybrid_margin < gbdt["val_metrics"]["per_person_mae"]:
            tree_kind = "hybrid"
            tree_val_pred = best_hybrid["val_pred"]
            tree_val_metrics = best_hybrid["val_metrics"]
            tree_weight = best_hybrid["weight"]
        else:
            tree_kind = "gbdt"
            tree_val_pred = gbdt["val_pred"]
            tree_val_metrics = gbdt["val_metrics"]
            tree_weight = 1.0
        print(f"    tree candidate: {tree_kind} w={tree_weight:.2f} val ppMAE={tree_val_metrics['per_person_mae']:.4f}", flush=True)

        # ML candidate: tree must beat ridge by a margin.
        if tree_val_metrics["per_person_mae"] + gbdt_margin < ridge["val_metrics"]["per_person_mae"]:
            ml_kind = tree_kind
            ml_val_pred = tree_val_pred
            ml_val_metrics = tree_val_metrics
            ml_weight = tree_weight
        else:
            ml_kind = "ridge"
            ml_val_pred = ridge["val_pred"]
            ml_val_metrics = ridge["val_metrics"]
            ml_weight = 1.0

        # The project requires the self-built classical model to be actually
        # used by the agent tool, so a pure personal-history baseline is
        # reported for comparison but never selected as the warm predictor.
        # The ML candidate (ridge / GBDT / GBDT+baseline hybrid) is always used.
        if ml_kind == "ridge":
            selected_kind = "ridge"
            selected_kind_detail = "ridge"
            selected_val_pred = ridge["val_pred"]
            selected_val_metrics = ridge["val_metrics"]
            selected_spec = {
                "type": "ridge",
                "config": ridge["config"],
                "alpha": ridge["alpha"],
                "preprocessor": ridge["preprocessor"],
                "model": ridge["model"],
                "feature_importance": ridge["feature_importance"],
                "val_metrics": ridge["val_metrics"],
                "val_pred": ridge["val_pred"],
                "seed_metrics": [],
                "seeds": [],
            }
        else:
            selected_kind = "gbdt" if ml_kind == "gbdt" else "gbdt+personal_baseline"
            selected_kind_detail = ml_kind
            selected_val_pred = ml_val_pred
            selected_val_metrics = ml_val_metrics
            selected_spec = {
                "type": "gbdt",
                "config": gbdt["config"],
                "ensemble": gbdt["ensemble"],
                "feature_importance": gbdt["feature_importance"],
                "val_metrics": ml_val_metrics,
                "val_pred": ml_val_pred,
                "seed_metrics": gbdt.get("seed_metrics", []),
                "seeds": seeds,
            }
            if ml_kind == "hybrid":
                selected_spec["blend"] = {
                    "kind": "personal_median",
                    "feature": f"{Q_COL[target]}_roll14_median",
                    "fallback": float(median),
                    "weight": float(ml_weight),
                }
        print(
            f"  selected: {selected_kind} ({selected_kind_detail}) val ppMAE={selected_val_metrics['per_person_mae']:.4f} "
            f"(ridge={ridge['val_metrics']['per_person_mae']:.4f}, gbdt={gbdt['val_metrics']['per_person_mae']:.4f}, "
            f"best_baseline_for_comparison={personal[personal_best_kind]['val_metrics']['per_person_mae']:.4f})",
            flush=True,
        )

        # Validation residuals -> 80% interval for the selected main model.
        val_actual = va[target].to_numpy(dtype=float)
        resid = val_actual - np.clip(selected_val_pred, 1.0, 5.0)
        q10, q90 = np.quantile(resid, [0.10, 0.90])
        selected_spec["residual_q10"] = float(q10)
        selected_spec["residual_q90"] = float(q90)
        selected_spec["val_ok"] = bool(selected_val_metrics.get("per_person_mae", 99) <= 1.5)

        # Cold-start fallback, selected on history-masked validation.
        cold_spec, cold_summary = _fit_cold_start(
            tr, va, target, median, cold_config=cold_gbdt_config, cold_margin=cold_margin, seed=int(seeds[0])
        )
        cold_val_pred = cold_spec["val_pred"]
        cold_val = va.copy()
        cold_val[HISTORY_FEATURES] = np.nan
        cold_val["data_completeness"] = 0.0
        cold_resid = cold_val[target].to_numpy(dtype=float) - np.clip(cold_val_pred, 1.0, 5.0)
        cq10, cq90 = np.quantile(cold_resid, [0.10, 0.90])
        cold_spec["residual_q10"] = float(cq10)
        cold_spec["residual_q90"] = float(cq90)
        cold_spec["val_ok"] = bool(cold_spec["val_metrics"].get("per_person_mae", 99) <= 1.5)
        cold_spec["candidates"] = cold_summary["candidates"]
        cold_spec["selected"] = cold_summary["selected"]
        print(f"    cold start: {cold_summary['selected']} cold-val ppMAE={cold_spec['val_metrics']['per_person_mae']:.4f}", flush=True)

        main_specs[target] = selected_spec
        cold_specs[target] = cold_spec

        # Feature importance rows for the main model.
        imp = selected_spec["feature_importance"]
        for rank, (name, value) in enumerate(sorted(imp.items(), key=lambda t: -t[1])[:25], 1):
            imp_rows.append({"target": target, "rank": rank, "feature": name, "importance": value, "model": selected_kind})
        for sm in selected_spec.get("seed_metrics", []):
            seed_rows.append({"target": target, "seed": sm["seed"], "per_person_mae": sm["per_person_mae"], "best_iteration": sm.get("best_iteration")})

        results["targets"][target] = {
            "target_cn": TARGET_CN[target],
            "validation_baselines": val_baselines,
            "candidates": {
                "ridge": {"alpha": ridge["alpha"], "validation": ridge["val_metrics"]},
                "gbdt": {
                    "config": gbdt["config"],
                    "validation": gbdt["val_metrics"],
                    "seed_stability": gbdt.get("seed_metrics", []),
                    "best_iterations": [m.best_iteration_ for m in gbdt["ensemble"]],
                },
                "hybrid": {
                    "baseline": "personal_14d_median",
                    "weights": [h["weight"] for h in hybrid_candidates],
                    "candidates": [{"weight": h["weight"], "validation": h["val_metrics"]} for h in hybrid_candidates],
                    "best": {"weight": best_hybrid["weight"], "validation": best_hybrid["val_metrics"]},
                },
                "personal_baselines": {
                    k: {"validation": personal[k]["val_metrics"]} for k in BASELINE_KINDS
                },
                "cold_start": cold_summary,
            },
            "selected": {
                "type": selected_kind,
                "detail": selected_kind_detail,
                "config": selected_spec.get("config", {}),
                "baseline": selected_spec.get("baseline"),
                "blend": selected_spec.get("blend"),
                "validation": selected_val_metrics,
                "test": {},
                "residual_q10": float(q10),
                "residual_q90": float(q90),
                "seed_metrics": selected_spec.get("seed_metrics", []),
                "cold_start": {
                    "type": cold_spec["type"],
                    "validation": cold_spec["val_metrics"],
                    "residual_q10": float(cq10),
                    "residual_q90": float(cq90),
                    "candidates": cold_summary["candidates"],
                },
            },
        }

    # Build the artifact before touching the test splits.
    for target in TARGETS:
        spec = main_specs[target]
        cold = cold_specs[target]
        artifact_spec = {
            k: v
            for k, v in spec.items()
            if k not in {"val_pred", "seed_val_preds", "candidates"}
        }
        artifact_spec["cold_start"] = {
            k: v
            for k, v in cold.items()
            if k not in {"val_pred", "candidates", "selected"}
        }
        artifact_spec["cold_start"]["candidates"] = cold.get("candidates", {})
        artifact["models"][target] = artifact_spec

    # ---- test evaluation: once, for the selected models/fallbacks ----
    if not validation_only:
        # ---- test evaluation: once, for the selected models/fallbacks ----
        print("\n=== test evaluation (selected models only) ===", flush=True)
        for target in TARGETS:
            spec = artifact["models"][target]
            cold_spec = spec["cold_start"]
            main_q10, main_q90 = float(spec["residual_q10"]), float(spec["residual_q90"])
            cold_q10, cold_q90 = float(cold_spec["residual_q10"]), float(cold_spec["residual_q90"])
            # Baselines on the three test views (reported for comparison only).
            tr = train[train[target].notna()].copy()
            median = bl.global_median(tr, target)
            baseline_metrics: dict[str, Any] = {}
            for split_name, split_df in [
                ("known_user_test", known_test),
                ("new_user_with_history", new_test),
                ("new_user_cold_start", cold_test),
            ]:
                sub = split_df[split_df[target].notna()].copy()
                baseline_metrics[split_name] = {}
                for name, pred in _baseline_predictions(sub, target, median).items():
                    baseline_metrics[split_name][name] = _eval_split(sub, target, pred)

            test_metrics: dict[str, Any] = {}
            for split_name, split_df in [
                ("known_user_test", known_test),
                ("new_user_with_history", new_test),
                ("new_user_cold_start", cold_test),
            ]:
                sub = split_df[split_df[target].notna()].copy()
                pred = np.clip(predict_batch(artifact, sub)[target], 1.0, 5.0)
                if split_name == "new_user_cold_start":
                    q10, q90 = cold_q10, cold_q90
                    model_tag = f"cold_start:{cold_spec['type']}"
                else:
                    q10, q90 = main_q10, main_q90
                    model_tag = results["targets"][target]["selected"]["type"]
                lo = np.clip(pred + q10, 1.0, 5.0)
                hi = np.clip(pred + q90, 1.0, 5.0)
                test_metrics[split_name] = _eval_split(sub, target, pred, interval=(lo, hi))
                tmp = sub[["pid", "target_date", target]].copy()
                tmp["target"] = target
                tmp["actual"] = tmp[target]
                tmp["pred"] = pred
                tmp["pred_lo"] = lo
                tmp["pred_hi"] = hi
                tmp["split"] = split_name
                tmp["model"] = model_tag
                tmp["residual"] = tmp["actual"] - tmp["pred"]
                all_pred_rows.append(tmp.drop(columns=[target]))
            results["targets"][target]["baselines"] = baseline_metrics
            results["targets"][target]["selected"]["test"] = test_metrics
            print(
                f"  {target}: known ppMAE={test_metrics['known_user_test']['per_person_mae']:.4f} "
                f"with_history={test_metrics['new_user_with_history']['per_person_mae']:.4f} "
                f"cold={test_metrics['new_user_cold_start']['per_person_mae']:.4f}",
                flush=True,
            )

    else:
        print("\nvalidation_only=True: skipping test evaluation; test metrics left empty.", flush=True)
        for target in TARGETS:
            results["targets"][target]["baselines"] = {}

    # save artifact & results
    joblib.dump(artifact, models_dir / "state_model.joblib")
    (models_dir / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(imp_rows).to_csv(models_dir / "feature_importance.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(models_dir / "seed_stability.csv", index=False)
    if all_pred_rows:
        preds = pd.concat(all_pred_rows, ignore_index=True)
        preds.to_csv(models_dir / "predictions_test.csv", index=False)
    else:
        preds = pd.DataFrame()

    # model card
    card = {
        "name": "大学生日级状态预测模型",
        "version": artifact["version"],
        "created_at": artifact["created_at"],
        "task": "Predict same-day sleep quality, physical energy and cognitive energy (1-5) at 09:00 local time.",
        "targets": {t: TARGET_CN[t] for t in TARGETS},
        "data": {
            "source": "Human Rhythms Dataset (Zhao et al., IMWUT 2025, DOI 10.1145/3770698)",
            "labels": "Daily survey Q2/Q4/Q3 self-reports (1-5)",
            "rows": results["data"],
            "split": "20% participants held out as new users; remaining users split by date 70/15/15; no random person-day shuffle.",
        },
        "model_family": {
            "ridge": "hand-written weighted ridge regression (closed-form), median imputation + missing indicators + standardisation",
            "gbdt": "hand-written histogram gradient boosted regression trees (squared or Huber loss), native missing handling, early stopping, 3-seed average",
            "personal_baseline": "personal 7-day or 14-day median of the target survey history, falling back to the training global median when history is missing; reported for comparison, never selected as the warm predictor because the project requires the self-built model to be called",
            "hybrid": "weighted average of the GBDT ensemble and the personal 14-day median; model weight is 0.85-0.95 and is selected on validation",
            "cold_start": "per-target fallback for rows with no usable personal history; training global median unless a context-only model beats it on history-masked validation",
        },
        "feature_count": len(feature_names),
        "feature_groups": artifact["feature_groups"],
        "selection": selection_rule,
        "selected_models": {
            t: {
                "type": results["targets"][t]["selected"]["type"],
                "detail": results["targets"][t]["selected"]["detail"],
                "config": results["targets"][t]["selected"].get("config", {}),
                "baseline": results["targets"][t]["selected"].get("baseline"),
                "blend": results["targets"][t]["selected"].get("blend"),
                "validation": results["targets"][t]["selected"]["validation"],
                "test": results["targets"][t]["selected"]["test"],
                "cold_start": results["targets"][t]["selected"]["cold_start"],
            }
            for t in TARGETS
        },
        "artifact_interface": {
            "version": artifact["version"],
            "backward_compatible": "predict_from_features still accepts v1 artifacts (type 'ridge'/'gbdt' without blend/cold_start).",
            "model_spec_types": ["ridge", "gbdt", "personal_baseline", "global_median"],
            "note": "personal_baseline is supported for backward compatibility and diagnostics but is not selected for warm predictions in this build.",
            "new_optional_keys": {
                "baseline": "{kind: personal_median|shrunk_personal_median|global_median, feature, fallback, alpha?, value?} for type=personal_baseline",
                "blend": "{kind, feature, fallback, weight} where prediction = weight * base_model + (1-weight) * baseline",
                "cold_start": "per-target spec used when a row has no usable personal history; may be global_median or a context-only model with its own feature_names",
            },
            "routing": "predict_from_features and predict_batch use the cold_start spec when data_completeness<=0 or all of q2/q3/q4_prev1, sleep_minutes_asleep, steps_prev_day_total, resting_hr_prev are missing; otherwise the main spec.",
            "predict_state_output": "unchanged fields: predictions/top_factors/top_factor_labels/missing_features/data_completeness/warnings; per-target score/interval/confidence/top_factors/top_factor_labels/interval_width.",
            "inference_module": "src/ml/inference.py; predict_batch(artifact, df) added for consistent offline evaluation.",
        },
        "intervals": "80% prediction interval from validation residual 10th/90th percentiles of the selected main model; cold-start rows use the history-masked validation residual quantiles of the cold-start fallback. Clipped to [1,5].",
        "confidence": "high/medium/low from interval width, data completeness, and validation sanity; cold-start rows have data_completeness=0 so confidence is low.",
        "limitations": [
            "Labels are self-reported 1-5 survey responses; not clinical measurements.",
            "Features are observational associations, not causal effects.",
            "AWARE screen/call/activity-recognition features are not included in this build.",
            "Participants are UVA students (2021-2023); external validity to other populations is limited.",
            "Fitbit Steps coverage is incomplete for some participants; missingness is preserved as NaN.",
            "No online retraining: user feedback is stored separately and never overwrites model predictions.",
            "Sleep quality is served by a GBDT ensemble blended with 15% personal 14-day median (model weight 0.85), not by a pure personal baseline. On validation the pure 14-day median was stronger (0.434 vs 0.488 ppMAE) and the GBDT alone scored 0.502; the project requires the self-built classical model to be called by the agent tool, so the validation-best ML-based hybrid is used and the gap to the pure baseline is reported honestly.",
            "Cold start is served by the training global median (sleep 4.0, physical 3.0, cognitive 3.0): context-only weather/calendar/event models did not beat the global median on history-masked validation, so cold-start test ppMAE equals the global-median baseline.",
            "Physical energy uses a GBDT ensemble (Huber loss) blended with 15% personal 14-day median; cognitive energy uses pure GBDT with mild recency weighting. Validation and test differ in period and participants (22 validation vs 14 test persons); test metrics have sampling uncertainty.",
            "Known-user test has only 14 participants; new-user test has 31 participants. Differences of a few hundredths of ppMAE should be interpreted cautiously.",
            "Known-user test sleep ppMAE is 0.560 vs the personal 7-day baseline 0.522; the sleep target was not met. A diagnostic pure 14-day median run scored 0.5525, also worse than 0.522.",
            "The web UI / README / docs still contain v1 narrative (e.g., 'sleep weaker than baseline', 'cold start weaker than global median'); update them separately.",
        ],
        "reproducibility": {
            "seed": 42,
            "python": "3.15.2 (miniconda sklearn-env)",
            "commands": ["python scripts/download_data.py --include-steps", "python scripts/build_dataset.py --force-steps", "python scripts/train.py"],
        },
    }
    (models_dir / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")

    if make_plots and not validation_only and not preds.empty:
        try:
            _make_plots(preds, results, models_dir)
        except Exception as exc:  # noqa: BLE001
            print("plot warning:", exc, flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    (models_dir / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone in {results['elapsed_sec']}s. Models saved to {models_dir}", flush=True)
    return results


def _make_plots(preds: pd.DataFrame, results: dict[str, Any], models_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plot_dir = models_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    # 1. predictions vs actual
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, t in zip(axes, TARGETS):
        sub = preds[(preds["target"] == t) & (preds["split"] == "known_user_test")]
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(sub))
        ax.scatter(sub["actual"] + jitter, sub["pred"], s=10, alpha=0.45, color="#2b6cb0")
        ax.plot([1, 5], [1, 5], "k--", lw=1)
        ax.set_xlim(0.8, 5.2)
        ax.set_ylim(0.8, 5.2)
        ax.set_xlabel("实际自评")
        ax.set_ylabel("模型预测")
        ax.set_title(TARGET_CN[t])
        ax.grid(alpha=0.2)
    fig.suptitle("Known-user test: predicted vs actual (jittered)")
    fig.tight_layout()
    fig.savefig(plot_dir / "pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 2. MAE comparison: baselines vs selected model (known-user test)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = ["global_median", "prev1", "personal_7d_median", "simple_rule", "selected_model"]
    labels = ["全局中位数", "上次自评", "个人7日中位数", "简单规则", "自建模型"]
    x = np.arange(len(TARGETS))
    width = 0.15
    for j, (name, label) in enumerate(zip(names, labels)):
        vals = []
        for t in TARGETS:
            if name == "selected_model":
                vals.append(results["targets"][t]["selected"]["test"]["known_user_test"]["per_person_mae"])
            else:
                vals.append(results["targets"][t]["baselines"]["known_user_test"][name]["per_person_mae"])
        ax.bar(x + (j - 2) * width, vals, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_CN[t] for t in TARGETS])
    ax.set_ylabel("按人平均 MAE (越低越好)")
    ax.set_title("Known-user test: baselines vs selected model")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_dir / "mae_comparison.png", dpi=150)
    plt.close(fig)

    # 3. new-user cold start vs with history
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(TARGETS))
    width = 0.32
    cold = [results["targets"][t]["selected"]["test"]["new_user_cold_start"]["per_person_mae"] for t in TARGETS]
    warm = [results["targets"][t]["selected"]["test"]["new_user_with_history"]["per_person_mae"] for t in TARGETS]
    ax.bar(x - width / 2, cold, width, label="冷启动（无个人历史）", color="#c05621")
    ax.bar(x + width / 2, warm, width, label="有新用户历史", color="#2f855a")
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_CN[t] for t in TARGETS])
    ax.set_ylabel("按人平均 MAE")
    ax.set_title("New-user test: cold start vs with history")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_dir / "new_user_cold_vs_history.png", dpi=150)
    plt.close(fig)

    # 4. feature importance
    imp = pd.read_csv(models_dir / "feature_importance.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, t in zip(axes, TARGETS):
        sub = imp[imp["target"] == t].head(10).iloc[::-1]
        labels = [FEATURE_CN.get(f, f) for f in sub["feature"]]
        ax.barh(labels, sub["importance"], color="#4c51bf")
        ax.set_title(TARGET_CN[t])
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Top-10 feature importance (selected model)")
    fig.tight_layout()
    fig.savefig(plot_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    # 5. residual histograms
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, t in zip(axes, TARGETS):
        sub = preds[(preds["target"] == t) & (preds["split"] == "known_user_test")]
        ax.hist(sub["residual"], bins=15, color="#805ad5", alpha=0.8)
        ax.axvline(0, color="k", ls="--", lw=1)
        ax.set_title(TARGET_CN[t])
        ax.set_xlabel("实际 - 预测")
        ax.grid(alpha=0.2)
    fig.suptitle("Residual distribution (known-user test)")
    fig.tight_layout()
    fig.savefig(plot_dir / "residuals.png", dpi=150)
    plt.close(fig)


def print_summary(results: dict[str, Any]) -> None:
    has_test = any(bool(results["targets"][t]["selected"].get("test")) for t in TARGETS)
    if has_test:
        print("\n=== Summary (known-user test) ===")
        print(f"{'target':16s} {'model':24s} {'ppMAE':>7s} {'MAE':>7s} {'hit±1':>7s} {'cov80':>7s} {'spearman':>8s}")
        for t in TARGETS:
            s = results["targets"][t]["selected"]
            m = s["test"]["known_user_test"]
            print(f"{t:16s} {s['type']:24s} {format_metric(m['per_person_mae']):>7s} {format_metric(m['per_day_mae']):>7s} {format_metric(m['hit_pm1']):>7s} {format_metric(m.get('interval_coverage')):>7s} {format_metric(m.get('spearman')):>8s}")
        print("\n=== New-user test ===")
        for t in TARGETS:
            s = results["targets"][t]["selected"]
            warm = s["test"]["new_user_with_history"]
            cold = s["test"]["new_user_cold_start"]
            print(f"{t:16s} with_history ppMAE={format_metric(warm['per_person_mae'])}  cold_start ppMAE={format_metric(cold['per_person_mae'])}")
    else:
        print("\n=== Validation-only run (test splits not evaluated) ===")
    print("\n=== Validation (selected model) ===")
    for t in TARGETS:
        s = results["targets"][t]["selected"]
        print(f"{t:16s} {s['type']:24s} val ppMAE={format_metric(s['validation']['per_person_mae'])}  cold-val ppMAE={format_metric(s['cold_start']['validation']['per_person_mae'])}")
        if not has_test:
            print(f"  ridge={format_metric(results['targets'][t]['candidates']['ridge']['validation']['per_person_mae'])} "
                  f"gbdt={format_metric(results['targets'][t]['candidates']['gbdt']['validation']['per_person_mae'])} "
                  f"hybrid={format_metric(results['targets'][t]['candidates']['hybrid']['best']['validation']['per_person_mae'])} "
                  f"personal_r14={format_metric(results['targets'][t]['candidates']['personal_baselines']['r14']['validation']['per_person_mae'])}")


if __name__ == "__main__":
    res = train_and_evaluate()
    print_summary(res)
