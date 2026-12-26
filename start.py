#!/usr/bin/env python3
"""One-command entry for the Energy Agent (recommended for GitHub users).

What it does
------------
1. Checks whether the trained model/tool bundle is present; if missing, fetches
   it (local ``dist/`` bundle or GitHub Release / ``MODEL_BUNDLE_URL``).
2. Detects a valid host LLM API.  If none is available and the terminal is
   interactive, offers a small setup wizard (or use ``--setup``); otherwise
   falls back to deterministic MockLLM.
3. Starts the web UI and opens http://127.0.0.1:8501 in the browser.

Examples
--------
    python start.py                    # setup + launch
    python start.py --setup            # configure API only (interactive)
    python start.py --check            # show model/API status only
    python start.py --fetch-model      # fetch model/tool bundle only
    python start.py --mock             # force MockLLM for this run
    python start.py --no-browser       # do not open browser
    python start.py --port 8502
"""
from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.agent.api_config import configure_llm, env_summary, get_provider_presets  # noqa: E402
from src.agent.llm import discover_host_apis, load_dotenv  # noqa: E402
from src.assets import bundle_status, fetch_bundle  # noqa: E402
from src.config import load_config  # noqa: E402

CONFIG = load_config()


def _mask_candidates(candidates: list[dict]) -> None:
    if not candidates:
        print("  (no API key found in env / .env / DSH credentials)")
        return
    for c in candidates:
        flag = "VALID" if c.get("valid") else "invalid"
        print(f"  - {c['name']:18s} {c['source']:16s} {c['masked']:8s} {flag:7s} {c.get('base_url')} / {c.get('model')}")
        if not c.get("valid"):
            print(f"      {str(c.get('detail'))[:160]}")


def _host_candidates() -> list[dict]:
    load_dotenv()
    llm_cfg = CONFIG.get("llm", {})
    return discover_host_apis(
        llm_cfg,
        include_dsh=bool(llm_cfg.get("use_dsh_credentials", True)),
        timeout=int(llm_cfg.get("validate_timeout_sec", 15)),
    )


def _print_status() -> int:
    bs = bundle_status()
    print("=" * 78)
    print("  精力预测与日程规划智能体 · 部署检查")
    print("=" * 78)
    print(f"model_ready={bs['model_ready']}  data_ready={bs['data_ready']}  virtual_health_ready={bs['virtual_health_ready']}")
    print(f"model_version={bs.get('model_version')}  bundle_source={bs.get('bundle_source')}")
    if not bs["model_ready"]:
        print("  -> 运行 python scripts/fetch_model.py（或 python start.py --fetch-model）")
    print("Host LLM API candidates:")
    _mask_candidates(_host_candidates())
    print("Local .env:", env_summary())
    print("=" * 78)
    return 0 if bs["model_ready"] else 1


def _interactive_setup(force: bool = False) -> int:
    candidates = _host_candidates()
    valid = [c for c in candidates if c.get("valid")]
    print("\nHost LLM API candidates:")
    _mask_candidates(candidates)
    if valid and not force:
        print(f"使用有效主机 API：{valid[0]['name']} -> {valid[0]['base_url']} / {valid[0]['model']}（自动检测）")
        return 0
    if not sys.stdin.isatty():
        print("非交互终端：跳过配置；无有效 Key 时将使用 MockLLM。")
        return 0
    presets = {p["id"]: p for p in get_provider_presets()}
    print("\n配置 LLM API（密钥只写入本机 .env，不打印、不上传）：")
    print("  1) DeepSeek 官方 API        https://api.deepseek.com/v1 / deepseek-chat")
    print("  2) 同济 AI 网关             https://agi.tongji.edu.cn/v1 / DeepSeek-V4.1-Flash")
    print("  3) OpenAI 官方             https://api.openai.com/v1 / gpt-4o-mini")
    print("  4) 自定义 OpenAI-compatible 接口")
    print("  5) 暂不配置，使用 MockLLM（离线演示）")
    if valid:
        print("  0) 保留当前自动检测结果")
    default = "0" if valid else "5"
    choice = input(f"选择 [{default}]: ").strip() or default
    if choice == "0":
        return 0
    if choice == "5":
        print("已跳过 API 配置；本次将使用 MockLLM（不写入 .env）。")
        return 0
    mapping = {"1": "deepseek", "2": "tongji", "3": "openai", "4": "custom"}
    pid = mapping.get(choice)
    if not pid:
        print("无效选择，跳过。")
        return 0
    preset = presets[pid]
    base = input(f"base_url [{preset.get('base_url') or 'https://.../v1'}]: ").strip() or preset.get("base_url", "")
    model = input(f"model [{preset.get('model') or 'model-name'}]: ").strip() or preset.get("model", "")
    for attempt in range(3):
        key = getpass.getpass("API Key（输入不回显）: ").strip()
        if not key:
            print("未输入 Key。")
            continue
        res = configure_llm(provider=pid, api_key=key, base_url=base, model=model)
        if res.get("ok"):
            print(res.get("message"))
            return 0
        print("失败：" + str(res.get("error")))
        if attempt < 2:
            again = input("重试？[Y/n]: ").strip().lower()
            if again == "n":
                break
    print("未配置成功；可稍后在网页右上角“设置 / API”中配置，或使用 MockLLM。")
    return 0


def _ensure_model(force: bool = False) -> bool:
    bs = bundle_status()
    if bs["model_ready"] and bs["data_ready"] and not force:
        print(f"模型已就绪：{bs.get('model_version')}（{bs.get('model_path')}）")
        return True
    print("模型未就绪，尝试拉取模型/工具包 ...")
    res = fetch_bundle(force=force)
    if res.get("ok"):
        print(res.get("message") or "模型包已就绪")
        return True
    print("拉取失败：" + str(res.get("error")))
    print("可选：1) 运行 python scripts/export_release.py 生成本地包；2) 设置 MODEL_BUNDLE_URL；")
    print("      3) 在 config.yaml 填写 assets.github_repo；4) 运行 scripts/build_dataset.py + scripts/train.py 重新训练。")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Energy Agent one-command launcher")
    parser.add_argument("--host", default=CONFIG.get("ui", {}).get("host", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(CONFIG.get("ui", {}).get("port", 8501)))
    parser.add_argument("--check", action="store_true", help="show deployment/API status and exit")
    parser.add_argument("--setup", action="store_true", help="interactive API setup only, then exit")
    parser.add_argument("--fetch-model", action="store_true", help="fetch the model/tool bundle and exit")
    parser.add_argument("--force-fetch", action="store_true", help="re-fetch bundle even if model exists")
    parser.add_argument("--mock", action="store_true", help="force MockLLM for this run (not persisted)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--no-setup", action="store_true", help="do not prompt for API setup")
    args = parser.parse_args()

    if args.check:
        return _print_status()
    if args.fetch_model:
        return 0 if _ensure_model(force=args.force_fetch) else 1
    if args.setup:
        return _interactive_setup(force=True)

    if not _ensure_model(force=args.force_fetch):
        return 1
    if args.mock:
        print("--mock: 本次运行强制使用 MockLLM（不写入 .env）。")
    elif not args.no_setup:
        _interactive_setup(force=False)

    env = os.environ.copy()
    if args.mock:
        env["LLM_PROVIDER"] = "mock"
    url = f"http://{args.host}:{args.port}"
    print("=" * 78)
    print("  精力预测与日程规划智能体")
    print(f"  UI:    {url}")
    print("  首次使用：点击右上角“设置 / API”可配置 API Key、检查/拉取模型。")
    print("  Ctrl+C to stop")
    print("=" * 78)

    def _open() -> None:
        time.sleep(2.5)
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass

    if not args.no_browser:
        threading.Thread(target=_open, daemon=True).start()
    cmd = [sys.executable, str(ROOT / "app.py"), "--host", args.host, "--port", str(args.port)]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    try:
        return int(proc.wait())
    except KeyboardInterrupt:
        print("\nStopping ...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
