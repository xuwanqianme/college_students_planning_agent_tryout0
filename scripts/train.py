#!/usr/bin/env python3
"""Train the hand-written ridge / gradient-boosting models and write artifacts.

Default (no arguments) reproduces the final ``models/`` artifacts and evaluates
the test splits once.

Exploratory runs
----------------
Pass ``--validation-only`` to skip the test splits entirely and write to
``models/experiments/runs/<name>/`` by default, so the final ``models/``
artifact is never overwritten.  ``--config`` accepts a JSON file with any of::

    {
      "gbdt_configs": [ {...}, ... ],
      "hybrid_weights": [0.85, 0.90, 0.95],
      "seeds": [42, 2024, 7],
      "ridge_alphas": [0.1, 1.0, 10.0, 100.0],
      "cold_gbdt_config": {...},
      "gbdt_over_ridge_margin": 0.005,
      "hybrid_over_gbdt_margin": 0.001,
      "cold_model_over_global_median_margin": 0.01,
      "validation_only": false,
      "name": "my_run",
      "output_dir": "models/experiments/runs/my_run"
    }

The standalone dashboard at ``models/experiments/dashboard.html`` can generate
such a config and the matching PowerShell command.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.trainer import print_summary, train_and_evaluate  # noqa: E402


def _load_config(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise SystemExit(f"config file not found: {p}")
    cfg = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise SystemExit("config must be a JSON object")
    return cfg


def _resolve_output(args: argparse.Namespace, cfg: dict[str, Any], validation_only: bool, name: str) -> tuple[Path, str | None]:
    out_dir = args.output_dir or cfg.get("output_dir")
    if out_dir:
        p = Path(out_dir)
        if not p.is_absolute():
            p = ROOT / p
        return p, name
    if validation_only or args.name or cfg.get("name"):
        return ROOT / "models" / "experiments" / "runs" / name, name
    return ROOT / "models", None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the hand-written state models.")
    parser.add_argument("--config", type=str, default=None, help="JSON file overriding GBDT configs / blend weights / selection margins.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for model artifacts (default: models/).")
    parser.add_argument("--name", type=str, default=None, help="Run name; also used as models/experiments/runs/<name> when no output-dir is given.")
    parser.add_argument("--validation-only", action="store_true", help="Do not evaluate the test splits (recommended for hyperparameter exploration).")
    parser.add_argument("--make-plots", action="store_true", help="Also write matplotlib plots (requires a compatible interpreter; see scripts/make_plots.py).")
    args = parser.parse_args(argv)

    cfg = _load_config(args.config) if args.config else {}
    validation_only = bool(args.validation_only or cfg.get("validation_only", False))
    name = args.name or cfg.get("name") or time.strftime("run_%Y%m%d_%H%M%S")
    out_path, run_label = _resolve_output(args, cfg, validation_only, name)

    kwargs: dict[str, Any] = {}
    if "gbdt_configs" in cfg:
        kwargs["gbdt_configs"] = cfg["gbdt_configs"]
    if "hybrid_weights" in cfg:
        kwargs["hybrid_weights"] = cfg["hybrid_weights"]
    if "seeds" in cfg:
        kwargs["seeds"] = cfg["seeds"]
    if "ridge_alphas" in cfg:
        kwargs["ridge_alphas"] = cfg["ridge_alphas"]
    if "cold_gbdt_config" in cfg:
        kwargs["cold_gbdt_config"] = cfg["cold_gbdt_config"]
    if "gbdt_over_ridge_margin" in cfg:
        kwargs["gbdt_margin"] = cfg["gbdt_over_ridge_margin"]
    if "hybrid_over_gbdt_margin" in cfg:
        kwargs["hybrid_margin"] = cfg["hybrid_over_gbdt_margin"]
    if "cold_model_over_global_median_margin" in cfg:
        kwargs["cold_margin"] = cfg["cold_model_over_global_median_margin"]
    make_plots = bool(args.make_plots or cfg.get("make_plots", False))

    print(f"output_dir={out_path} validation_only={validation_only} run_label={run_label}", flush=True)
    results = train_and_evaluate(
        models_dir=out_path,
        make_plots=make_plots,
        validation_only=validation_only,
        run_label=run_label,
        **kwargs,
    )
    print_summary(results)
    print(f"\nArtifacts written to: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
