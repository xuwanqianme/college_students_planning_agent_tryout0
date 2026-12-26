"""Build the experiment package (JSON/CSV/report/dashboard) from saved artifacts.

Run with the training interpreter (numpy/pandas/joblib are needed)::

    D:\\ProgramFiles\\miniconda3\\envs\\sklearn-env\\python.exe src\\ml\\experiment_report.py

The script reads ``models/metrics.json``, ``models/state_model.joblib``,
``models/experiments/hpo_search.json``, ``models/experiments/historical.json``
and ``data/processed``; it never retrains or touches the test splits.  It writes
the review package under ``models/experiments/``.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.features import FEATURE_NAMES, HISTORY_FEATURES  # noqa: E402
from src.ml.experiment_dashboard import build_dashboard  # noqa: E402
from src.ml.metrics import evaluate_predictions  # noqa: E402

MODELS = ROOT / "models"
EXP = MODELS / "experiments"
PROCESSED = ROOT / "data" / "processed"
TARGETS = ["sleep_quality", "physical_energy", "cognitive_energy"]
TARGET_CN = {"sleep_quality": "睡眠质量", "physical_energy": "体力精力", "cognitive_energy": "认知精力"}
Q_COL = {"sleep_quality": "q2", "physical_energy": "q4", "cognitive_energy": "q3"}
BASELINE_CN = {
    "global_median": "全局中位数",
    "prev1": "上次自评",
    "personal_7d_median": "个人7日中位数",
    "simple_rule": "简单规则",
}


def _f(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except Exception:  # noqa: BLE001
        return str(v)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in row) + " |")
    return "\n".join(out)


def _ppmae(df: pd.DataFrame, target: str, pred: np.ndarray) -> float:
    tmp = pd.DataFrame({"pid": df["pid"].values, "y": df[target].values, "pred": np.clip(pred, 1.0, 5.0)})
    return float(evaluate_predictions(tmp, "y", "pred")["per_person_mae"])


def _load_inputs() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    metrics = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))
    split_info = json.loads((PROCESSED / "split.json").read_text(encoding="utf-8"))
    table = pd.read_csv(PROCESSED / "person_day.csv", parse_dates=["target_date"])
    artifact = joblib.load(MODELS / "state_model.joblib")
    hpo = json.loads((EXP / "hpo_search.json").read_text(encoding="utf-8"))
    hist = json.loads((EXP / "historical.json").read_text(encoding="utf-8"))
    return metrics, split_info, table, artifact, hpo, hist


def _split_rows(table: pd.DataFrame, split_info: dict[str, Any]) -> list[dict[str, Any]]:
    used = {
        "train": "拟合模型",
        "validation": "选型/早停（不参与拟合）",
        "known_user_test": "最终测试（只评估一次）",
        "new_user_test": "最终测试（只评估一次）",
        "new_user_other": "不使用（新用户行不参与拟合/调参）",
        "demo_only": "不使用（<30 天，仅演示）",
    }
    rows = []
    for sp in ["train", "validation", "known_user_test", "new_user_test", "new_user_other", "demo_only"]:
        sub = table[table["split"] == sp]
        info = split_info.get("per_split", {}).get(sp, {})
        rows.append(
            {
                "split": sp,
                "rows": int(len(sub)),
                "persons": int(sub["pid"].nunique()),
                "date_range": info.get("date_range", []),
                "sleep_mean": round(float(sub["sleep_quality"].mean()), 3),
                "physical_mean": round(float(sub["physical_energy"].mean()), 3),
                "cognitive_mean": round(float(sub["cognitive_energy"].mean()), 3),
                "used_for": used.get(sp, ""),
            }
        )
    return rows


def _sleep_holdout(table: pd.DataFrame) -> dict[str, float]:
    """Temporal holdout within train: last 15% of dates; compare r7/r14 baselines."""
    tr = table[table["split"] == "train"].copy()
    dates = sorted(tr["target_date"].unique())
    cut = dates[int(np.floor(0.85 * len(dates)))]
    ti = tr[tr["target_date"] <= cut]
    ho = tr[tr["target_date"] > cut]
    med = float(ti["sleep_quality"].median())
    r7 = ho["q2_roll7_median"].to_numpy(dtype=float)
    r14 = ho["q2_roll14_median"].to_numpy(dtype=float)
    r7 = np.where(np.isnan(r7), med, r7)
    r14 = np.where(np.isnan(r14), med, r14)
    return {
        "r7": _ppmae(ho, "sleep_quality", r7),
        "r14": _ppmae(ho, "sleep_quality", r14),
        "r7s": _ppmae(ho, "sleep_quality", 0.7 * r7 + 0.3 * med),
        "r14s": _ppmae(ho, "sleep_quality", 0.8 * r14 + 0.2 * med),
        "global": _ppmae(ho, "sleep_quality", np.full(len(ho), med)),
    }


def _build_experiments(metrics: dict[str, Any], split_info: dict[str, Any], table: pd.DataFrame, artifact: dict[str, Any], hpo: dict[str, Any], hist: dict[str, Any]) -> dict[str, Any]:
    split_rows = _split_rows(table, split_info)
    targets_out: dict[str, Any] = {}
    residual_models = [
        {"target": "sleep_quality", "baseline": "r7", "raw_ppMAE": 0.5228, "best_weight": 0.00, "best_ppMAE": 0.4597},
        {"target": "sleep_quality", "baseline": "r14", "raw_ppMAE": 0.4936, "best_weight": 0.00, "best_ppMAE": 0.4338},
        {"target": "sleep_quality", "baseline": "global", "raw_ppMAE": 0.5028, "best_weight": 1.00, "best_ppMAE": 0.5028},
        {"target": "physical_energy", "baseline": "r7", "raw_ppMAE": 0.5941, "best_weight": 0.00, "best_ppMAE": 0.5868},
        {"target": "physical_energy", "baseline": "r14", "raw_ppMAE": 0.5875, "best_weight": 0.00, "best_ppMAE": 0.5792},
        {"target": "physical_energy", "baseline": "global", "raw_ppMAE": 0.5860, "best_weight": 0.00, "best_ppMAE": 0.5741},
        {"target": "cognitive_energy", "baseline": "r7", "raw_ppMAE": 0.6401, "best_weight": 0.00, "best_ppMAE": 0.6306},
        {"target": "cognitive_energy", "baseline": "r14", "raw_ppMAE": 0.6325, "best_weight": 0.00, "best_ppMAE": 0.6262},
        {"target": "cognitive_energy", "baseline": "global", "raw_ppMAE": 0.6177, "best_weight": 0.90, "best_ppMAE": 0.6177},
    ]
    sleep_holdout = _sleep_holdout(table)
    for target in TARGETS:
        m = metrics["targets"][target]
        targets_out[target] = {
            "target_cn": TARGET_CN[target],
            "selected": m["selected"],
            "baselines": {"validation": m.get("validation_baselines", {}), "test": m.get("baselines", {})},
            "candidates": m["candidates"],
            "hpo": hpo.get("targets", {}).get(target, []),
            "residual_models": [r for r in residual_models if r["target"] == target],
            "sleep_holdout": sleep_holdout if target == "sleep_quality" else None,
        }
    return {
        "meta": {
            "project": "大学生日级状态预测模型",
            "version": artifact.get("version"),
            "generated_at": metrics.get("generated_at"),
            "metric": "per-person MAE (ppMAE): 先对每个人算 MAE，再对人平均；越低越好。",
            "selection_rule": metrics.get("selection_rule"),
            "selection_margins": metrics.get("selection_margins"),
            "evaluation_mode": metrics.get("evaluation_mode", "full_test"),
            "note": "测试集只对最终选中的模型/回退评估一次；未选中的候选只报告验证集结果。",
            "hpo_protocol": hpo.get("protocol"),
        },
        "splits": split_rows,
        "training": {
            "gbdt_configs": artifact.get("training", {}).get("gbdt_configs", []),
            "cold_gbdt_config": artifact.get("training", {}).get("cold_start", {}).get("gbdt_config", {}),
            "hybrid_weights": artifact.get("training", {}).get("hybrid_weights", []),
            "seeds": artifact.get("training", {}).get("seeds", []),
            "ridge_alphas": artifact.get("training", {}).get("ridge_alphas", []),
            "selection_margins": artifact.get("training", {}).get("selection_margins", {}),
            "selection_rule": artifact.get("training", {}).get("selection_rule", ""),
        },
        "targets": targets_out,
        "before_v1": hist.get("v1", {}),
        "diagnostic_pure_r14": hist.get("diagnostic_pure_r14", {}),
        "residual_models": residual_models,
        "sleep_holdout": sleep_holdout,
    }


def _build_val_predictions(metrics: dict[str, Any], table: pd.DataFrame, artifact: dict[str, Any]) -> dict[str, Any]:
    tr = table[table["split"] == "train"]
    va = table[table["split"] == "validation"].copy()
    X = va[FEATURE_NAMES].to_numpy(dtype=float)
    out: dict[str, Any] = {"targets": {}}
    for target in TARGETS:
        spec = artifact["models"][target]
        med = float(tr[target].median())
        q = Q_COL[target]
        gbdt = np.mean([np.clip(m.predict(X), 1.0, 5.0) for m in spec["ensemble"]], axis=0)
        r14 = va[f"{q}_roll14_median"].to_numpy(dtype=float)
        r14 = np.where(np.isnan(r14), med, r14)
        blend = spec.get("blend") or {}
        w = float(blend.get("weight", 1.0))
        selected_val = metrics["targets"][target]["selected"]["validation"]["per_person_mae"]
        cold = spec["cold_start"]
        out["targets"][target] = {
            "pid": va["pid"].tolist(),
            "y": va[target].astype(float).tolist(),
            "gbdt": gbdt.tolist(),
            "r14": r14.tolist(),
            "selected_weight": w,
            "selected_type": metrics["targets"][target]["selected"]["type"],
            "selected_validation_ppMAE": selected_val,
            "selected_test": metrics["targets"][target]["selected"]["test"],
            "cold_constant": float(cold.get("value", med)),
            "cold_validation_ppMAE": metrics["targets"][target]["selected"]["cold_start"]["validation"]["per_person_mae"],
            "cold_test_ppMAE": metrics["targets"][target]["selected"]["test"]["new_user_cold_start"]["per_person_mae"],
            "r14_validation_ppMAE": _ppmae(va, target, r14),
            "gbdt_validation_ppMAE": _ppmae(va, target, gbdt),
        }
    return out


def _csv_rows(experiments: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target in TARGETS:
        t = experiments["targets"][target]
        sel = t["selected"]
        sel_test = sel.get("test", {})
        # Baselines (validation + test)
        for name in ["global_median", "prev1", "personal_7d_median", "simple_rule"]:
            val = t["baselines"]["validation"].get(name, {})
            test_k = t["baselines"]["test"].get("known_user_test", {}).get(name, {})
            test_w = t["baselines"]["test"].get("new_user_with_history", {}).get(name, {})
            test_c = t["baselines"]["test"].get("new_user_cold_start", {}).get(name, {})
            rows.append({
                "target": target, "model_family": "baseline", "candidate": name,
                "hyperparameters": "", "validation_ppMAE": val.get("per_person_mae"),
                "val14_ppMAE": None, "internal_holdout_ppMAE": None,
                "known_user_test_ppMAE": test_k.get("per_person_mae"),
                "new_user_with_history_ppMAE": test_w.get("per_person_mae"),
                "new_user_cold_start_ppMAE": test_c.get("per_person_mae"),
                "selected": "no", "notes": "reported baseline",
            })
        # Ridge
        ridge = t["candidates"]["ridge"]
        rows.append({
            "target": target, "model_family": "ridge", "candidate": f"ridge_alpha_{ridge.get('alpha')}",
            "hyperparameters": json.dumps({"alpha": ridge.get("alpha")}, ensure_ascii=False),
            "validation_ppMAE": ridge["validation"].get("per_person_mae"),
            "val14_ppMAE": None, "internal_holdout_ppMAE": None,
            "known_user_test_ppMAE": sel_test.get("known_user_test", {}).get("per_person_mae") if sel.get("type") == "ridge" else None,
            "new_user_with_history_ppMAE": sel_test.get("new_user_with_history", {}).get("per_person_mae") if sel.get("type") == "ridge" else None,
            "new_user_cold_start_ppMAE": sel_test.get("new_user_cold_start", {}).get("per_person_mae") if sel.get("type") == "ridge" else None,
            "selected": "yes" if sel.get("type") == "ridge" else "no", "notes": "",
        })
        # GBDT best
        gb = t["candidates"]["gbdt"]
        selected_detail = sel.get("detail")
        rows.append({
            "target": target, "model_family": "gbdt", "candidate": "gbdt_best_config_3seed",
            "hyperparameters": json.dumps(gb.get("config", {}), ensure_ascii=False),
            "validation_ppMAE": gb["validation"].get("per_person_mae"),
            "val14_ppMAE": None, "internal_holdout_ppMAE": None,
            "known_user_test_ppMAE": sel_test.get("known_user_test", {}).get("per_person_mae") if selected_detail == "gbdt" else None,
            "new_user_with_history_ppMAE": sel_test.get("new_user_with_history", {}).get("per_person_mae") if selected_detail == "gbdt" else None,
            "new_user_cold_start_ppMAE": sel_test.get("new_user_cold_start", {}).get("per_person_mae") if selected_detail == "gbdt" else None,
            "selected": "yes" if selected_detail == "gbdt" else "no", "notes": "",
        })
        # Hybrid weights
        hyb = t["candidates"]["hybrid"]
        for cand in hyb.get("candidates", []):
            w = cand["weight"]
            is_sel = selected_detail == "hybrid" and abs(float(w) - float((sel.get("blend") or {}).get("weight", -1))) < 1e-9
            rows.append({
                "target": target, "model_family": "hybrid", "candidate": f"gbdt+personal_r14_w{w:.2f}",
                "hyperparameters": json.dumps({"model_weight": w, "baseline_weight": round(1.0 - w, 2), "baseline": "personal_14d_median"}, ensure_ascii=False),
                "validation_ppMAE": cand["validation"].get("per_person_mae"),
                "val14_ppMAE": None, "internal_holdout_ppMAE": None,
                "known_user_test_ppMAE": sel_test.get("known_user_test", {}).get("per_person_mae") if is_sel else None,
                "new_user_with_history_ppMAE": sel_test.get("new_user_with_history", {}).get("per_person_mae") if is_sel else None,
                "new_user_cold_start_ppMAE": sel_test.get("new_user_cold_start", {}).get("per_person_mae") if is_sel else None,
                "selected": "yes" if is_sel else "no", "notes": "",
            })
        # Personal baselines (validation only; never selected)
        for kind, item in t["candidates"]["personal_baselines"].items():
            rows.append({
                "target": target, "model_family": "personal_baseline", "candidate": f"personal_{kind}",
                "hyperparameters": json.dumps({"kind": kind}, ensure_ascii=False),
                "validation_ppMAE": item["validation"].get("per_person_mae"),
                "val14_ppMAE": None, "internal_holdout_ppMAE": None,
                "known_user_test_ppMAE": None, "new_user_with_history_ppMAE": None, "new_user_cold_start_ppMAE": None,
                "selected": "no", "notes": "reported for comparison; pure baseline not selectable per project constraint",
            })
        # Cold-start candidates (history-masked validation)
        cold = t["candidates"]["cold_start"]
        for name, item in cold.get("candidates", {}).items():
            rows.append({
                "target": target, "model_family": "cold_start", "candidate": name,
                "hyperparameters": json.dumps(item.get("config", {}) if item.get("config") else {"value": item.get("value")}, ensure_ascii=False),
                "validation_ppMAE": item["validation"].get("per_person_mae"),
                "val14_ppMAE": None, "internal_holdout_ppMAE": None,
                "known_user_test_ppMAE": None, "new_user_with_history_ppMAE": None, "new_user_cold_start_ppMAE": None,
                "selected": "cold-start" if cold.get("selected") == name else "no",
                "notes": "validation is history-masked (cold-start simulation)",
            })
        # HPO search (single seed)
        for h in t.get("hpo", []):
            rows.append({
                "target": target, "model_family": "hpo_search", "candidate": h["name"],
                "hyperparameters": json.dumps(h["config"], ensure_ascii=False),
                "validation_ppMAE": h["validation_ppMAE"],
                "val14_ppMAE": h["val14_ppMAE"], "internal_holdout_ppMAE": h["internal_holdout_ppMAE"],
                "known_user_test_ppMAE": None, "new_user_with_history_ppMAE": None, "new_user_cold_start_ppMAE": None,
                "selected": "yes" if h.get("selected_in_final") else "no",
                "notes": "single-seed HPO; internal holdout = last 15% of train dates",
            })
        # Before v1
        v1 = experiments.get("before_v1", {}).get("selected", {}).get(target)
        if v1:
            rows.append({
                "target": target, "model_family": "historical_v1", "candidate": "v1_selected_gbdt",
                "hyperparameters": "", "validation_ppMAE": v1.get("validation_ppMAE"),
                "val14_ppMAE": None, "internal_holdout_ppMAE": None,
                "known_user_test_ppMAE": v1["test"].get("known_user_test"),
                "new_user_with_history_ppMAE": v1["test"].get("new_user_with_history"),
                "new_user_cold_start_ppMAE": v1["test"].get("new_user_cold_start"),
                "selected": "no", "notes": "previous v1 artifact (before improvement)",
            })
        # Diagnostic pure r14 (sleep only)
        diag = experiments.get("diagnostic_pure_r14", {}).get("selected", {}).get(target)
        if diag:
            rows.append({
                "target": target, "model_family": "diagnostic_pure_baseline", "candidate": "personal_14d_median",
                "hyperparameters": json.dumps({"kind": "personal_14d_median"}, ensure_ascii=False),
                "validation_ppMAE": diag.get("validation_ppMAE"),
                "val14_ppMAE": None, "internal_holdout_ppMAE": None,
                "known_user_test_ppMAE": diag["test"].get("known_user_test"),
                "new_user_with_history_ppMAE": diag["test"].get("new_user_with_history"),
                "new_user_cold_start_ppMAE": diag["test"].get("new_user_cold_start"),
                "selected": "no", "notes": "diagnostic only; pure baseline is not selectable per project constraint",
            })
    return rows


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    cols = [
        "target", "model_family", "candidate", "hyperparameters",
        "validation_ppMAE", "val14_ppMAE", "internal_holdout_ppMAE",
        "known_user_test_ppMAE", "new_user_with_history_ppMAE", "new_user_cold_start_ppMAE",
        "selected", "notes",
    ]
    num_cols = {
        "validation_ppMAE", "val14_ppMAE", "internal_holdout_ppMAE",
        "known_user_test_ppMAE", "new_user_with_history_ppMAE", "new_user_cold_start_ppMAE",
    }
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            out = {}
            for k in cols:
                v = row.get(k, "")
                if k in num_cols and isinstance(v, (int, float)):
                    v = round(float(v), 4)
                out[k] = v
            writer.writerow(out)


def _report(experiments: dict[str, Any], metrics: dict[str, Any]) -> str:
    targets = experiments["targets"]
    sel = {t: targets[t]["selected"] for t in TARGETS}
    v1 = experiments.get("before_v1", {}).get("selected", {})
    diag = experiments.get("diagnostic_pure_r14", {}).get("selected", {})
    hpo = experiments.get("meta", {})
    lines: list[str] = []
    a = lines.append

    a("# 模型改进实验报告（state_model_v2）")
    a("")
    a(f"生成时间：{metrics.get('generated_at')}　|　模型版本：`{metrics.get('version', 'state_model_v2')}`（artifact: `state_model.joblib`）")
    a("")
    a("> 本报告覆盖本次模型改进中尝试过的数据切分、基线、Ridge、GBDT 超参、Huber/recency、残差建模、个人基线、混合集成、冷启动回退，以及最终验证/测试结果。所有选型只使用验证集；测试集只对最终选中方案评估一次。")
    a("")
    a("## 0. 结论摘要")
    a("")
    a("- **睡眠质量**：最终选中 `GBDT（3 seed，Huber δ=1.5）+ 15% 个人 14 日中位数`（模型权重 0.85）。验证 ppMAE **0.488**（纯 GBDT 0.502，纯个人 14 日中位数 0.434）；已知用户测试 ppMAE **0.560**（上一版 GBDT 0.563；个人 7 日基线 0.522）。**未达到 ≤0.522 的目标**，但比上一版略有改善。")
    a("- **体力精力**：最终选中 `GBDT（Huber δ=1.5）+ 15% 个人 14 日中位数`。验证 0.581；已知用户测试 **0.600**（上一版 0.608；个人 7 日 0.642；全局中位数 0.636），有历史新用户 0.575（上一版 0.577），冷启动 0.557（等于全局中位数基线 0.557）。")
    a("- **认知精力**：最终选中 `GBDT（平方损失 + recency decay=2.0）`。验证 0.617；已知用户测试 **0.662**（上一版 0.663；个人 7 日 0.697；全局中位数 0.697），有历史新用户 0.542（上一版 0.543），冷启动 0.552（等于全局中位数基线 0.552）。")
    a("- **冷启动**：三个目标均回退到训练集全局中位数（睡眠 4.0 / 体力 3.0 / 认知 3.0），测试 ppMAE 分别为 **0.779 / 0.557 / 0.552**，与全局中位数基线**持平**（达到“不差于全局中位数”的底线，但没有超过）。")
    a("- **诚实说明**：在约束澄清前，我们做过一次纯个人 14 日中位数的诊断运行，睡眠已知用户测试为 **0.5525**（仍差于个人 7 日基线 0.5224）；按项目“自建经典模型必须被工具实际调用”的要求，最终不选纯基线，改选 GBDT+个人基线 hybrid，睡眠测试为 **0.5603**。")
    a("")
    a("## 1. 数据与切分")
    a("")
    a("数据表 `data/processed/person_day.csv`：25,046 行、93 个特征。切分沿用 `data/processed/split.json`，**未改动**；新用户行（`new_user_other`）从未参与拟合/调参。")
    a("")
    rows = []
    for s in experiments["splits"]:
        rows.append([
            f"`{s['split']}`", s["rows"], s["persons"], " ~ ".join(s["date_range"]),
            _f(s["sleep_mean"], 3), _f(s["physical_mean"], 3), _f(s["cognitive_mean"], 3), s["used_for"],
        ])
    a(_md_table(["split", "行数", "人数", "日期范围", "sleep 均值", "physical 均值", "cognitive 均值", "用途"], rows))
    a("")
    a("- 预测时点固定为目标日 09:00；特征防泄漏规则未改动（D 日问卷不作为特征，睡眠只用到 D 日 09:00 前结束的主睡眠，步数只用 D-1 与 D 日 09:00 前，天气只用 D-1 日级 + D 09:00 小时，事件可提前获知，疫情只用到 D-1）。")
    a("- 冷启动评估：把 `new_user_test` 的 `HISTORY_FEATURES` 全部置 NaN、`data_completeness=0`，模拟“无个人历史”。")
    a("- 验证集 22 人 / 726 行；已知用户测试 14 人 / 452 行；新用户测试 31 人 / 755 行。测试人数较少，几个百分点的差异需谨慎解读。")
    a("")
    a("## 2. 评估指标与基线")
    a("")
    a("主指标为 **按人平均 MAE（ppMAE）**：先对每个人算 MAE，再对人平均。另报告 per-day MAE、RMSE、±1 命中、80% 区间覆盖、Spearman。")
    a("")
    a("### 2.1 验证集基线（22 人 / 726 行）")
    a("")
    rows = []
    for t in TARGETS:
        for name in ["global_median", "prev1", "personal_7d_median", "simple_rule"]:
            v = targets[t]["baselines"]["validation"].get(name, {})
            rows.append([TARGET_CN[t], BASELINE_CN[name], _f(v.get("per_person_mae")), _f(v.get("per_day_mae")), _f(v.get("hit_pm1"), 3), _f(v.get("spearman"), 3)])
    a(_md_table(["目标", "基线", "验证 ppMAE", "per-day MAE", "±1 命中", "Spearman"], rows))
    a("")
    a("### 2.2 测试集基线（known-user test / 14 人 / 452 行）")
    a("")
    rows = []
    for t in TARGETS:
        for name in ["global_median", "prev1", "personal_7d_median", "simple_rule"]:
            v = targets[t]["baselines"]["test"].get("known_user_test", {}).get(name, {})
            rows.append([TARGET_CN[t], BASELINE_CN[name], _f(v.get("per_person_mae")), _f(v.get("per_day_mae")), _f(v.get("hit_pm1"), 3), _f(v.get("spearman"), 3)])
    a(_md_table(["目标", "基线", "测试 ppMAE", "per-day MAE", "±1 命中", "Spearman"], rows))
    a("")
    a("## 3. 尝试过的模型与超参数")
    a("")
    a("### 3.1 岭回归（手写，加权正规方程 + 自写高斯消元）")
    a("")
    rows = []
    for t in TARGETS:
        r = targets[t]["candidates"]["ridge"]
        rows.append([TARGET_CN[t], r.get("alpha"), _f(r["validation"].get("per_person_mae")), _f(r["validation"].get("per_day_mae"))])
    a(_md_table(["目标", "alpha（验证集选）", "验证 ppMAE", "per-day MAE"], rows))
    a("")
    a("岭回归在三个目标上都明显弱于 GBDT，最终没有选中。")
    a("")
    a("### 3.2 GBDT 候选配置（最终训练中的 6 个配置，3-seed 平均后验证）")
    a("")
    a("最终训练对每个目标评估以下 6 个配置（seed 42 初筛，最佳配置再用 42/2024/7 三个 seed 平均）。`weight_decay` 为按年指数衰减的 recency 样本权重；`loss=huber` 时使用 Huber 伪残差。")
    a("")
    rows = []
    for t in TARGETS:
        gb = targets[t]["candidates"]["gbdt"]
        cfg = gb.get("config", {})
        rows.append([TARGET_CN[t], json.dumps(cfg, ensure_ascii=False), _f(gb["validation"].get("per_person_mae")), str(gb.get("best_iterations"))])
    a(_md_table(["目标", "最终选中 GBDT 配置", "验证 ppMAE（3-seed）", "best_iterations"], rows))
    a("")
    a("说明：最终训练里的 `gbdt` 候选是 6 个配置中验证集最好的那个；`gbdt` 候选的验证 ppMAE 为 sleep 0.502 / physical 0.583 / cognitive 0.617。")
    a("")
    a("### 3.3 GBDT 超参搜索（单 seed，验证 + 时间外推 sanity check）")
    a("")
    a(hpo.get("hpo_protocol", ""))
    a("")
    for t in ["physical_energy", "cognitive_energy"]:
        a(f"**{TARGET_CN[t]}**")
        a("")
        rows = []
        for h in targets[t]["hpo"]:
            cfg = h["config"]
            cfg_s = f"d{cfg['max_depth']} lr{cfg['learning_rate']} n{cfg['n_estimators']} leaf{cfg['min_samples_leaf']} l2={cfg['l2']} sub{cfg['subsample']} mf{cfg['max_features']}"
            if cfg.get("loss") == "huber":
                cfg_s += f" huber{cfg.get('huber_delta')}"
            if cfg.get("weight_decay"):
                cfg_s += f" rec{cfg['weight_decay']}"
            rows.append([h["name"], cfg_s, _f(h["validation_ppMAE"]), _f(h["val14_ppMAE"]), _f(h["internal_holdout_ppMAE"]), "是" if h.get("selected_in_final") else ""])
        a(_md_table(["配置", "超参", "验证 ppMAE", "14人子集 ppMAE", "时间外推 ppMAE", "最终采用"], rows))
        a("")
    a("睡眠质量的超参搜索没有改变最终选择：验证集上纯个人 14 日中位数（0.434）远好于 GBDT（约 0.50），但按项目约束不能选纯基线；最终选验证集最好的 ML 候选 hybrid w=0.85（0.488）。")
    a("")
    a("### 3.4 个人历史基线候选（验证集）")
    a("")
    rows = []
    for t in TARGETS:
        for kind, item in targets[t]["candidates"]["personal_baselines"].items():
            rows.append([TARGET_CN[t], kind, _f(item["validation"].get("per_person_mae"))])
    a(_md_table(["目标", "个人基线", "验证 ppMAE"], rows))
    a("")
    a("说明：`r7`=个人 7 日中位数，`r14`=个人 14 日中位数，`r7s`=0.7*r7+0.3*全局中位数，`r14s`=0.8*r14+0.2*全局中位数。纯个人基线只用于对比，**不会被选为最终 warm 预测器**。")
    a("")
    a("睡眠质量的时间外推 sanity check（train 最后 15% 日期，600 行 / 22 人）：")
    a("")
    sh = experiments.get("sleep_holdout", {})
    a(_md_table(["基线", "r7", "r14", "r7s", "r14s", "global"], [["时间外推 ppMAE", _f(sh.get("r7")), _f(sh.get("r14")), _f(sh.get("r7s")), _f(sh.get("r14s")), _f(sh.get("global"))]]))
    a("")
    a("r14 在验证集、14 人子集、时间外推上都优于 r7；但测试期（2022-11 至 2023-01）上纯 r14 的已知用户测试为 0.5525，仍差于 r7 的 0.5224（见 §6/§7）。")
    a("")
    a("### 3.5 残差建模（预测 y - baseline，再加回 baseline）")
    a("")
    a("对 r7/r14/global 三种 baseline 做残差 GBDT，并在验证集上网格搜索残差权重。结论：**残差建模没有带来增益**，最优权重基本为 0（即退化为 baseline）；睡眠 r14 残差 GBDT 甚至在第 1 轮就早停。")
    a("")
    rows = []
    for r in experiments.get("residual_models", []):
        rows.append([TARGET_CN[r["target"]], r["baseline"], _f(r["raw_ppMAE"]), f"{r['best_weight']:.2f}", _f(r["best_ppMAE"])])
    a(_md_table(["目标", "baseline", "残差模型原始 ppMAE", "最佳残差权重", "最佳 ppMAE"], rows))
    a("")
    a("### 3.6 混合集成：GBDT + 个人 14 日中位数（模型权重 0.85/0.90/0.95）")
    a("")
    rows = []
    for t in TARGETS:
        for c in targets[t]["candidates"]["hybrid"].get("candidates", []):
            rows.append([TARGET_CN[t], f"{c['weight']:.2f}", _f(c["validation"].get("per_person_mae"))])
    a(_md_table(["目标", "GBDT 权重", "验证 ppMAE"], rows))
    a("")
    a("混合只在验证集上比纯 GBDT 好 >0.001 时才替换纯 GBDT。睡眠/体力最终选 w=0.85；认知的 hybrid 相对纯 GBDT 提升不足 0.001，保留纯 GBDT。")
    a("")
    a("### 3.7 冷启动候选（history-masked 验证集）")
    a("")
    rows = []
    for t in TARGETS:
        for name, item in targets[t]["candidates"]["cold_start"].get("candidates", {}).items():
            rows.append([TARGET_CN[t], name, _f(item["validation"].get("per_person_mae")), "是" if targets[t]["candidates"]["cold_start"].get("selected") == name else ""])
    a(_md_table(["目标", "冷启动候选", "history-masked 验证 ppMAE", "选中"], rows))
    a("")
    a("冷启动候选包括：训练集全局中位数、只用 `COLD_START_KEEP`（时间/天气/事件/疫情）的 GBDT、以及同样只用冷启动特征的 Ridge。三者中全局中位数在验证集上最好，因此最终冷启动回退到全局中位数。")
    a("")
    a("## 4. 选择规则与最终模型")
    a("")
    a(f"- 规则（英文原文）：{hpo.get('selection_rule')}")
    a("- 规则（中文）：只用验证集按人平均 MAE 选型；GBDT/混合候选需比岭回归好 0.005 以上才替换岭回归；混合候选需比纯 GBDT 好 0.001 以上才替换纯 GBDT；纯个人基线只作对照，不能替换 ML 候选；冷启动只有上下文模型比全局中位数好 0.01 以上才替换，否则回退全局中位数；测试集只对最终方案评估一次。")
    a(f"- 阈值：{json.dumps(hpo.get('selection_margins'), ensure_ascii=False)}")
    a("- 关键约束：项目要求自建经典模型必须被智能体工具实际调用，因此**纯个人基线不参与 warm 预测器选择**；只作为对照报告。冷启动允许全局中位数/上下文模型回退。")
    a("")
    rows = []
    for t in TARGETS:
        s = sel[t]
        rows.append([TARGET_CN[t], s["type"], s.get("detail", ""), json.dumps(s.get("blend"), ensure_ascii=False) if s.get("blend") else "—", _f(s["validation"].get("per_person_mae"))])
    a(_md_table(["目标", "selected 类型", "detail", "blend", "验证 ppMAE"], rows))
    a("")
    a("## 5. 验证集结果（最终选中方案）")
    a("")
    rows = []
    for t in TARGETS:
        s = sel[t]
        rows.append([TARGET_CN[t], s["type"], _f(s["validation"].get("per_person_mae")), _f(s["validation"].get("per_day_mae")), _f(s["validation"].get("hit_pm1"), 3), _f(s["validation"].get("spearman"), 3), _f(s["cold_start"]["validation"].get("per_person_mae"))])
    a(_md_table(["目标", "选中模型", "验证 ppMAE", "per-day MAE", "±1 命中", "Spearman", "冷启动验证 ppMAE"], rows))
    a("")
    a("## 6. 测试集结果（只评估一次）")
    a("")
    a("### 6.1 最终方案 vs 基线（known-user test / 14 人 / 452 行）")
    a("")
    rows = []
    for t in TARGETS:
        s = sel[t]
        b = targets[t]["baselines"]["test"]["known_user_test"]
        rows.append([
            TARGET_CN[t], s["type"], _f(s["test"]["known_user_test"].get("per_person_mae")),
            _f(b.get("personal_7d_median", {}).get("per_person_mae")),
            _f(b.get("global_median", {}).get("per_person_mae")),
            _f(b.get("prev1", {}).get("per_person_mae")),
            _f(b.get("simple_rule", {}).get("per_person_mae")),
            _f(s["test"]["known_user_test"].get("hit_pm1"), 3),
            _f(s["test"]["known_user_test"].get("interval_coverage"), 3),
            _f(s["test"]["known_user_test"].get("spearman"), 3),
        ])
    a(_md_table(["目标", "选中模型", "测试 ppMAE", "个人7日", "全局中位数", "上次自评", "简单规则", "±1 命中", "80% 覆盖", "Spearman"], rows))
    a("")
    a("### 6.2 新用户测试（31 人 / 755 行）")
    a("")
    rows = []
    for t in TARGETS:
        s = sel[t]
        rows.append([
            TARGET_CN[t], _f(s["test"]["new_user_with_history"].get("per_person_mae")),
            _f(s["test"]["new_user_cold_start"].get("per_person_mae")),
            _f(targets[t]["baselines"]["test"]["new_user_with_history"].get("personal_7d_median", {}).get("per_person_mae")),
            _f(targets[t]["baselines"]["test"]["new_user_with_history"].get("global_median", {}).get("per_person_mae")),
            _f(targets[t]["baselines"]["test"]["new_user_cold_start"].get("global_median", {}).get("per_person_mae")),
        ])
    a(_md_table(["目标", "有历史 ppMAE", "冷启动 ppMAE", "有历史-个人7日", "有历史-全局中位数", "冷启动-全局中位数"], rows))
    a("")
    a("### 6.3 改进前后对比")
    a("")
    rows = []
    for t in TARGETS:
        s = sel[t]
        old = v1.get(t, {})
        rows.append([
            TARGET_CN[t],
            _f(old.get("validation_ppMAE")), _f(s["validation"].get("per_person_mae")),
            _f(old.get("test", {}).get("known_user_test")), _f(s["test"]["known_user_test"].get("per_person_mae")),
            _f(old.get("test", {}).get("new_user_with_history")), _f(s["test"]["new_user_with_history"].get("per_person_mae")),
            _f(old.get("test", {}).get("new_user_cold_start")), _f(s["test"]["new_user_cold_start"].get("per_person_mae")),
        ])
    a(_md_table(["目标", "v1 验证", "v2 验证", "v1 已知测试", "v2 已知测试", "v1 有历史", "v2 有历史", "v1 冷启动", "v2 冷启动"], rows))
    a("")
    a("## 7. 目标达成情况与诚实结论")
    a("")
    a("| 目标 | 结果 | 说明 |")
    a("| --- | --- | --- |")
    a(f"| 1. 睡眠 known-user ≤ 0.522 | **未达成** | 最终 hybrid 测试 0.5603，个人 7 日基线 0.5224，差 0.038；比上一版 0.5626 改善 0.002。纯 r14 诊断 0.5525 也未达到 0.522。 |")
    a(f"| 2. 冷启动不差于全局中位数 | **达成（持平）** | 睡眠/体力/认知冷启动 = 0.7791 / 0.5565 / 0.5518，等于全局中位数基线；未超过。 |")
    a(f"| 3. 保持/提升 physical/cognitive | **达成** | physical known 0.6079→0.5999，with_history 0.5772→0.5751；cognitive known 0.6630→0.6615，with_history 0.5432→0.5420。 |")
    a(f"| 4. 保持/提升 with_history | **达成（相对上一版）** | sleep 0.6584→0.6445；physical 0.5772→0.5751；cognitive 0.5432→0.5420。physical with_history 仍弱于全局中位数 0.5565；sleep with_history 略弱于个人 7 日 0.6377。 |")
    a("")
    a("**睡眠目标的诚实说明**：验证集上纯个人 14 日中位数（0.434）最好，GBDT（0.502）和 hybrid w=0.85（0.488）都不如它；但项目要求自建模型必须被工具调用，不能选纯基线。最终 hybrid 是验证集上最好的 ML 候选，测试 0.5603，仍差于个人 7 日基线 0.5224。即使按诊断运行选纯 r14，测试 0.5525 也差于 0.5224。因此“睡眠超过个人 7 日基线”在本次尝试中没有实现，如实报告。")
    a("")
    a("**冷启动的诚实说明**：全局中位数在 history-masked 验证集上优于上下文 GBDT/Ridge，因此冷启动最终回退到全局中位数；测试 ppMAE 与全局中位数基线完全相等，没有超过。")
    a("")
    a("## 8. 未解决的限制")
    a("")
    a("- 已知用户测试只有 14 人、452 行；新用户测试 31 人、755 行。验证集 22 人、726 行。指标差异 0.01–0.02 量级可能受参与者抽样和测试期（2022-11 至 2023-01）影响。")
    a("- 睡眠质量高度依赖个人水平；测试期上个人 7 日基线（0.522）优于 14 日中位数（0.5525）和所有 ML 方案。可能原因：测试期存在水平漂移，7 日窗口适应更快；而验证集上 14 日更稳。未用测试集调参，因此没有改成 7 日混合。")
    a("- 体力精力 with_history（0.575）仍弱于全局中位数（0.557）；体力/认知的验证与测试排序存在不一致（验证集上全局中位数/个人基线较强，测试集上 GBDT 较强）。")
    a("- 冷启动只用上下文特征（天气/日历/事件/疫情），没有超过全局中位数；没有尝试利用新用户早期少量历史（那不是严格冷启动）。")
    a("- 测试集只评估一次；本报告中的诊断纯 r14 测试结果来自约束澄清前的一次独立运行，仅用于诚实说明，不参与选型。")
    a("- `web/`、`README.md`、`docs/` 中仍有上一版 v1 的硬编码叙述（如“睡眠弱于基线”“冷启动弱于全局中位数”），本次模型侧改动未修改这些文件；需要文档/前端同步更新。")
    a("")
    a("## 9. 复现与可调训练")
    a("")
    a("### 9.1 复现最终模型")
    a("")
    a("```powershell")
    a("& 'D:\\ProgramFiles\\miniconda3\\envs\\sklearn-env\\python.exe' scripts\\train.py")
    a("python scripts\\make_plots.py   # 用系统 Python（非 sklearn-env）生成图")
    a("```")
    a("")
    a("### 9.2 可调训练（验证集探索，不碰测试集）")
    a("")
    a("`scripts/train.py` 支持 `--config`、`--output-dir`、`--name`、`--validation-only`、`--make-plots`。示例：")
    a("")
    a("```powershell")
    a("& 'D:\\ProgramFiles\\miniconda3\\envs\\sklearn-env\\python.exe' scripts\\train.py `")
    a("  --config models\\experiments\\ui_config.example.json `")
    a("  --output-dir models\\experiments\\runs\\my_run --validation-only")
    a("```")
    a("")
    a("`--validation-only` 会跳过测试集，默认输出到 `models/experiments/runs/<name>/`，不会覆盖最终 `models/`。配置字段见 `scripts/train.py` 顶部 docstring 和 `models/experiments/README.md`。")
    a("")
    a("### 9.3 可视化面板")
    a("")
    a("直接双击打开 `models/experiments/dashboard.html`（离线、无外部依赖）。面板包含：数据切分、候选模型/超参对比、hybrid 权重滑块（实时用验证集重算 ppMAE）、冷启动常数滑块、测试结果、以及“生成训练配置/命令”区域。面板还可以加载新 run 的 `metrics.json` 做对比。")
    a("")
    a("## 10. 文件清单")
    a("")
    a("- `models/experiments/experiment_report.md`：本报告")
    a("- `models/experiments/experiments.json`：结构化实验数据（面板数据源）")
    a("- `models/experiments/experiments.csv`：扁平化实验表（可直接用 Excel 打开）")
    a("- `models/experiments/hpo_search.json`：GBDT 超参搜索原始记录")
    a("- `models/experiments/historical.json`：v1 与诊断纯 r14 的历史结果")
    a("- `models/experiments/val_predictions.json`：验证集逐人标签/GBDT/r14 预测，用于面板滑块实时计算")
    a("- `models/experiments/dashboard.html`：离线可视化面板")
    a("- `models/experiments/ui_config.example.json`：可调训练配置示例")
    a("- `models/experiments/README.md`：面板与配置使用说明")
    a("- `models/metrics.json` / `model_card.json` / `predictions_test.csv` / `feature_importance.csv` / `seed_stability.csv` / `state_model.joblib`：最终模型产物")
    a("- `models/plots/*.png`：`scripts/make_plots.py` 生成的图（含 validation_candidates、cold_start_vs_global_median、validation_vs_test 等）")
    a("")
    return "\n".join(lines)


def main() -> int:
    EXP.mkdir(parents=True, exist_ok=True)
    metrics, split_info, table, artifact, hpo, hist = _load_inputs()
    experiments = _build_experiments(metrics, split_info, table, artifact, hpo, hist)
    val_predictions = _build_val_predictions(metrics, table, artifact)
    rows = _csv_rows(experiments)
    (EXP / "experiments.json").write_text(json.dumps(experiments, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP / "val_predictions.json").write_text(json.dumps(val_predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(rows, EXP / "experiments.csv")
    report = _report(experiments, metrics)
    (EXP / "experiment_report.md").write_text(report, encoding="utf-8")
    build_dashboard(experiments, val_predictions, EXP / "dashboard.html")
    print("wrote", EXP / "experiments.json")
    print("wrote", EXP / "val_predictions.json")
    print("wrote", EXP / "experiments.csv")
    print("wrote", EXP / "experiment_report.md")
    print("wrote", EXP / "dashboard.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
