#!/usr/bin/env python3
"""Fetch the trained model/tool bundle when models/ is missing.

Usage:
    python scripts/fetch_model.py                # auto: env / config / local dist / GitHub release
    python scripts/fetch_model.py --check        # show status and resolved source
    python scripts/fetch_model.py --dry-run      # print source without downloading
    python scripts/fetch_model.py --url URL      # explicit bundle URL
    python scripts/fetch_model.py --bundle PATH  # explicit local zip
    python scripts/fetch_model.py --force        # re-extract even if model exists

After fetching, run ``python start.py`` (or ``python app.py``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assets import bundle_status, fetch_bundle, resolve_bundle_source  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch trained model/tool bundle")
    parser.add_argument("--url", default=None, help="bundle URL (overrides config/env)")
    parser.add_argument("--bundle", default=None, help="local bundle zip path")
    parser.add_argument("--force", action="store_true", help="re-extract even if model is ready")
    parser.add_argument("--check", action="store_true", help="print status only")
    parser.add_argument("--dry-run", action="store_true", help="print resolved source without downloading")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    explicit = args.bundle or args.url
    status = bundle_status()
    source = resolve_bundle_source(explicit)
    if args.check or args.dry_run:
        out = {"status": status, "resolved_source": source, "model_ready": status["model_ready"]}
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            print(f"model_ready={status['model_ready']} data_ready={status['data_ready']} virtual_health_ready={status['virtual_health_ready']}")
            print(f"model_version={status['model_version']}")
            print(f"bundle_source={source}")
            if not status["model_ready"]:
                print("next: python scripts/fetch_model.py")
        return 0 if (args.dry_run or (status["model_ready"] and status["data_ready"])) else 1

    result = fetch_bundle(explicit=explicit, force=args.force)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result.get("message") or result.get("error") or result)
        if result.get("skipped"):
            print("model already ready; use --force to re-fetch.")
        if result.get("ok") and not result.get("skipped"):
            print(f"model_version={result.get('model_version')} extracted={result.get('extracted_files')}")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
