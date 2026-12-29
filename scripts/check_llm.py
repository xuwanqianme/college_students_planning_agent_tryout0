#!/usr/bin/env python3
"""Check which host LLM APIs are configured and usable (no secrets printed).

Usage:
    python scripts/check_llm.py
    python scripts/check_llm.py --no-dsh

It checks process env, project `.env`, and (by default) the DSH host credential
store `~/.dsh/.credentials.yaml` (refs.TONGJI_AI_API_KEY), validating each key
with GET {base_url}/models.  `DEEPSEEK_API_KEY` is checked explicitly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.llm import KEY_ORDER, _mask, _read_dsh_refs, discover_host_apis, load_dotenv  # noqa: E402
from src.config import load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-dsh", action="store_true", help="do not read DSH host credentials")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args()
    cfg = load_config().get("agent", {}).get("llm", {})
    load_dotenv()
    rows = discover_host_apis(cfg, include_dsh=not args.no_dsh)
    by_name = {r["name"]: r for r in rows}

    if args.json:
        print(json.dumps({"checked": rows, "dsh_credentials_present": bool(_read_dsh_refs())}, ensure_ascii=False, indent=2))
        return 0

    print("Host LLM API check (keys are masked; no secret is printed)")
    print("=" * 78)
    print("Note: surrounding quotes/whitespace in env values are trimmed automatically.")
    print(f"{'key name':22s} {'source':16s} {'key':10s} {'valid':7s} {'base_url / model'}")
    print("-" * 78)
    for r in rows:
        print(f"{r['name']:22s} {r['source']:16s} {r['masked']:10s} {str(r['valid']):7s} {r['base_url']} / {r['model']}")
        if not r["valid"]:
            print(f"  detail: {r['detail']}")
    if not rows:
        print("No key found in env / .env / DSH credentials.")
    print("-" * 78)
    ds = by_name.get("DEEPSEEK_API_KEY")
    if ds:
        print(f"DEEPSEEK_API_KEY: present in {ds['source']} ({ds['masked']}), valid={ds['valid']} ({ds['detail']})")
    else:
        print("DEEPSEEK_API_KEY: not configured")
    valid = [r for r in rows if r["valid"]]
    if valid:
        print(f"Auto mode would use: {valid[0]['name']} -> {valid[0]['base_url']} / {valid[0]['model']}")
    else:
        print("Auto mode would fall back to deterministic MockLLM.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
