#!/usr/bin/env python3
"""Generate report plots from the saved evaluation artifacts.

The training environment's numpy/BLAS build is not compatible with matplotlib,
so this helper is intended to be run with a separate Python that has a working
matplotlib (e.g. the user's base Python).  It only reads CSV/JSON artifacts and
does not retrain anything.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TARGETS = ["sleep_quality", "physical_energy", "cognitive_energy"]
TARGET_CN = {"sleep_quality": "睡眠质量", "physical_energy": "体力精力", "cognitive_energy": "认知精力"}
FEATURE_CN = {
    "q2_prev1": "上次睡眠质量",
    "q3_prev1": "上次认知精力",
    "q4_prev1": "上次体力精力",
    "q2_roll7_mean": "近7日平均睡眠质量",
    "q2_roll14_median": "近14日睡眠质量中位数",
    "q3_roll7_mean": "近7日平均认知精力",
    "q3_roll14_median": "近14日认知精力中位数",
    "q4_roll7_mean": "近7日平均体力精力",
    "q4_roll14_median": "近14日体力精力中位数",
    "global_median": "全局中位数",
    "q2_roll7_std": "近7日睡眠质量波动",
    "sleep_minutes_asleep": "昨晚睡眠时长",
    "sleep_minutes_in_bed": "昨晚卧床时长",
    "sleep_minutes_dev_personal": "睡眠时长较个人基线偏差",
    "sleep_efficiency_dev_personal": "睡眠效率较个人基线偏差",
    "sleep_minutes_roll7_mean": "近7晚平均睡眠时长",
    "steps_today_until_T": "今日9点前步数",
    "steps_prev_day_total": "昨日步数",
    "steps_roll7_mean": "近7日平均步数",
    "resting_hr_prev": "昨日静息心率",
    "resting_hr_roll7_mean": "近7日平均静息心率",
    "q7_mental_demand_prev1": "昨日心理负荷",
    "q9_pace_prev1": "昨日节奏紧迫感",
    "q8_physical_demand_prev1": "昨日体力负荷",
    "q3_roll7_std": "近7日认知精力波动",
    "q4_roll7_std": "近7日体力精力波动",
    "q5_roll7_mean": "近7日平均情绪精力",
    "q5_roll14_median": "近14日情绪精力中位数",
    "n_valid_days_14": "近14日有效问卷天数",
    "q6_physical_roll7_mean": "近7日体育活动量",
    "q6_professional_roll7_mean": "近7日专业活动量",
    "day_of_week": "星期",
    "is_weekend": "周末",
    "month": "月份",
    "semester_week": "学期周",
    "days_since_start": "距学期开始天数",
    "weather_temp_09": "今日9点气温",
    "weather_temp_mean_prev": "昨日均温",
    "weather_wind_kmh_prev": "昨日最大风速",
    "weather_cloud_prev": "昨日云量",
    "sleep_minutes_roll7_std": "近7晚睡眠时长波动",
    "sleep_start_clock": "入睡时间",
    "sleep_end_clock": "起床时间",
    "sleep_midpoint": "睡眠中点",
    "covid_cases_prev_day": "昨日新增病例",
}


def main() -> int:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plot_dir = MODELS / "plots"
    plot_dir.mkdir(exist_ok=True)
    preds = pd.read_csv(MODELS / "predictions_test.csv")
    results = json.loads((MODELS / "metrics.json").read_text(encoding="utf-8"))
    imp = pd.read_csv(MODELS / "feature_importance.csv")

    # 1. predicted vs actual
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

    # 2. MAE comparison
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

    # 3. new user cold vs history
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

    # 5. residuals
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

    # 6. validation candidate comparison (why each target selected its model)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    cand_specs = [
        ("ridge", "岭回归", lambda c: c.get("ridge", {}).get("validation", {})),
        ("gbdt", "GBDT", lambda c: c.get("gbdt", {}).get("validation", {})),
        ("hybrid", "GBDT+个人基线", lambda c: c.get("hybrid", {}).get("best", {}).get("validation", {})),
        ("personal", "个人14日中位数", lambda c: c.get("personal_baselines", {}).get("r14", {}).get("validation", {})),
    ]
    x = np.arange(len(TARGETS))
    width = 0.15
    for j, (key, label, getter) in enumerate(cand_specs):
        vals = []
        for t in TARGETS:
            c = results["targets"][t].get("candidates", {})
            vals.append(getter(c).get("per_person_mae", np.nan))
        ax.bar(x + (j - 2) * width, vals, width, label=label)
    selected_vals = [
        results["targets"][t]["selected"]["validation"].get("per_person_mae", np.nan) for t in TARGETS
    ]
    ax.bar(x + 2 * width, selected_vals, width, label="选中方案", color="#2f855a")
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_CN[t] for t in TARGETS])
    ax.set_ylabel("验证集按人平均 MAE (越低越好)")
    ax.set_title("Validation candidates: baselines vs ML vs selected")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_dir / "validation_candidates.png", dpi=150)
    plt.close(fig)

    # 7. cold start: selected fallback vs global median baseline
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(TARGETS))
    width = 0.32
    cold_sel = [results["targets"][t]["selected"]["test"]["new_user_cold_start"]["per_person_mae"] for t in TARGETS]
    cold_gm = [
        results["targets"][t]["baselines"]["new_user_cold_start"]["global_median"]["per_person_mae"] for t in TARGETS
    ]
    ax.bar(x - width / 2, cold_sel, width, label="冷启动选中方案", color="#c05621")
    ax.bar(x + width / 2, cold_gm, width, label="全局中位数基线", color="#718096")
    for i, (a, b) in enumerate(zip(cold_sel, cold_gm)):
        ax.text(i - width / 2, a + 0.01, f"{a:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, b + 0.01, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_CN[t] for t in TARGETS])
    ax.set_ylabel("按人平均 MAE")
    ax.set_title("New-user cold start: selected fallback vs global median")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_dir / "cold_start_vs_global_median.png", dpi=150)
    plt.close(fig)

    # 8. selected model: validation vs test splits
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(TARGETS))
    width = 0.2
    series = [
        ("validation", "验证集", lambda s: s["validation"]),
        ("known", "已知用户测试", lambda s: s["test"]["known_user_test"]),
        ("warm", "新用户(有历史)", lambda s: s["test"]["new_user_with_history"]),
        ("cold", "冷启动", lambda s: s["test"]["new_user_cold_start"]),
    ]
    for j, (key, label, getter) in enumerate(series):
        vals = []
        for t in TARGETS:
            vals.append(getter(results["targets"][t]["selected"]).get("per_person_mae", np.nan))
        ax.bar(x + (j - 1.5) * width, vals, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_CN[t] for t in TARGETS])
    ax.set_ylabel("按人平均 MAE (越低越好)")
    ax.set_title("Selected model: validation vs test views")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_dir / "validation_vs_test.png", dpi=150)
    plt.close(fig)

    print("plots written to", plot_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
