#!/usr/bin/env python3
"""Download the Human Rhythms Dataset subset used by this project.

Only the Python standard library is required.  GitHub is often slow/blocked in
some networks, so downloads go through https://gh-proxy.com/ first and fall
back to direct GitHub URLs.  Git-LFS pointer files are detected automatically
and re-fetched from the media endpoint; if the LFS object itself is absent the
file is recorded as missing instead of being saved as a fake CSV.

Usage (from the project root, inside the miniconda sklearn env):
    python scripts/download_data.py
    python scripts/download_data.py --include-steps
    python scripts/download_data.py --include-steps --steps-pids a48,a4k,acy
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPO = "HAI-lab-UVA/Human-Rhythms-Dataset"
BRANCH = "main"
GH_PROXY = "https://gh-proxy.com/"
API_TREE = f"https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1"
TREE_CACHE = RAW / "_github_tree.json"
MANIFEST = RAW / "_download_manifest.json"
LFS_MARK = b"version https://git-lfs.github.com/spec/v1"

DEFAULT_GROUPS = {
    "surveys": ["Cleaned_Raw_Data/Surveys/Daily_Surveys/"],
    "sleep": ["Cleaned_Raw_Data/Fitbit/Sleep_Summary/"],
    "heart_rate": ["Cleaned_Raw_Data/Fitbit/Heart_Rate_Summary/"],
    "weather": [
        "Additional_Data/Weather/Daily_Weather.csv",
        "Additional_Data/Weather/Hourly_Weather.csv",
        "Additional_Data/Weather/Weather_Descriptions.json",
    ],
    "events": [
        "Additional_Data/University_Events.csv",
        "Additional_Data/COVID_Data.csv",
    ],
    "demographics": ["Cleaned_Raw_Data/Surveys/Participant_Demographics.csv"],
}
STEPS_PREFIX = "Cleaned_Raw_Data/Fitbit/Steps/"


def http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; human-rhythms-course-project/1.0)",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def load_tree(force: bool = False) -> list[dict]:
    if TREE_CACHE.exists() and not force:
        try:
            return json.loads(TREE_CACHE.read_text(encoding="utf-8"))
        except Exception:
            pass
    last = None
    for attempt in range(3):
        try:
            data = json.loads(http_get(API_TREE, timeout=90).decode("utf-8"))
            tree = data["tree"]
            TREE_CACHE.parent.mkdir(parents=True, exist_ok=True)
            TREE_CACHE.write_text(json.dumps(tree), encoding="utf-8")
            return tree
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not fetch GitHub tree: {last}")


def is_lfs_pointer(data: bytes) -> bool:
    return data[: len(LFS_MARK)] == LFS_MARK


def candidates(repo_path: str) -> list[str]:
    raw = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{repo_path}"
    media = f"https://media.githubusercontent.com/media/{REPO}/{BRANCH}/{repo_path}"
    return [
        GH_PROXY + raw,
        GH_PROXY + media,
        raw,
        media,
    ]


def download_one(repo_path: str, force: bool = False) -> dict:
    local = RAW / repo_path
    if local.exists() and not force:
        size = local.stat().st_size
        if size > 0 and not is_lfs_pointer(local.read_bytes()[:200]):
            return {"path": repo_path, "status": "cached", "bytes": size}
    local.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in candidates(repo_path):
        try:
            data = http_get(url, timeout=120)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url.split('/')[2]}: {type(exc).__name__}: {str(exc)[:80]}")
            continue
        if not data:
            errors.append(f"{url.split('/')[2]}: empty")
            continue
        if is_lfs_pointer(data):
            errors.append(f"{url.split('/')[2]}: lfs-pointer")
            continue
        local.write_bytes(data)
        return {"path": repo_path, "status": "ok", "bytes": len(data)}
    return {"path": repo_path, "status": "missing", "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-steps", action="store_true", help="also download minute-level Fitbit Steps (large)")
    parser.add_argument("--steps-pids", default="", help="comma separated participant ids to download Steps for")
    parser.add_argument("--groups", default="", help="comma separated subset of: " + ",".join(DEFAULT_GROUPS) + ",steps")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    tree = load_tree()
    blobs = [x for x in tree if x.get("type") == "blob"]
    groups = set(g.strip() for g in args.groups.split(",") if g.strip()) or set(DEFAULT_GROUPS)
    if args.include_steps:
        groups.add("steps")
    steps_pids = {p.strip() for p in args.steps_pids.split(",") if p.strip()}

    paths: list[str] = []
    for group, prefixes in DEFAULT_GROUPS.items():
        if group not in groups:
            continue
        for x in blobs:
            if any(x["path"].startswith(p) for p in prefixes):
                if x["path"].endswith(".csv") or x["path"].endswith(".json"):
                    paths.append(x["path"])
    if "steps" in groups:
        for x in blobs:
            if not x["path"].startswith(STEPS_PREFIX) or not x["path"].endswith(".csv"):
                continue
            if steps_pids and Path(x["path"]).stem not in steps_pids:
                continue
            paths.append(x["path"])

    # de-duplicate while preserving order
    paths = list(dict.fromkeys(paths))
    print(f"Downloading {len(paths)} files to {RAW} ...")
    RAW.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    t0 = time.time()
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_one, p, args.force): p for p in paths}
        done = 0
        for fut in futures.as_completed(futs):
            p = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"path": p, "status": "error", "errors": [str(exc)[:200]]}
            results.append(res)
            done += 1
            if res["status"] != "cached" or done % 25 == 0:
                print(f"[{done}/{len(paths)}] {res['status']:7s} {p} {res.get('bytes', '')}")
    manifest = {
        "repo": REPO,
        "branch": BRANCH,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.time() - t0, 1),
        "files": sorted(results, key=lambda r: r["path"]),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    from collections import Counter

    print("Summary:", dict(Counter(r["status"] for r in results)))
    print("Manifest:", MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
