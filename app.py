#!/usr/bin/env python3
"""Unified interactive web entry for the energy-prediction + planning agent.

Run from the project root inside the miniconda sklearn-env:
    python app.py
Then open http://127.0.0.1:8501

The web UI and the offline evaluation both call the same EnergyAgent.run()
entry point.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.agent.agent import EnergyAgent  # noqa: E402
from src.agent.api_config import configure_llm, env_summary, get_provider_presets  # noqa: E402
from src.agent.llm import build_llm, describe_llm, discover_host_apis  # noqa: E402
from src.assets import bundle_status, fetch_bundle  # noqa: E402
from src.config import load_config  # noqa: E402
from src.tools.health_app import read_health_app  # noqa: E402

WEB_DIR = ROOT / "web"
CONFIG = load_config()
AGENT: EnergyAgent | None = None
AGENT_LOCK = threading.Lock()
USERS_CACHE: list[dict[str, Any]] | None = None


def get_agent() -> EnergyAgent:
    global AGENT
    if AGENT is None:
        AGENT = EnergyAgent(CONFIG)
    return AGENT


def reload_agent() -> None:
    """Drop the cached agent after API/model settings changed (thread-safe)."""
    global AGENT, USERS_CACHE
    with AGENT_LOCK:
        AGENT = None
        USERS_CACHE = None


def get_setup_status() -> dict[str, Any]:
    """Safe deployment/setup status for the UI setup panel (no secrets)."""
    bs = bundle_status()
    llm_cfg = CONFIG.get("llm", {})
    llm_info: dict[str, Any] = {}
    mode = "unavailable"
    if bs["model_ready"]:
        try:
            agent = get_agent()
            llm_info = describe_llm(agent.llm)
            mode = agent.llm_mode
        except Exception as exc:  # noqa: BLE001
            llm_info = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        try:
            llm = build_llm(llm_cfg)
            llm_info = describe_llm(llm)
            mode = getattr(llm, "mode", "mock")
        except Exception as exc:  # noqa: BLE001
            llm_info = {"error": f"{type(exc).__name__}: {exc}"}
    is_mock = bool(llm_info.get("is_mock")) or str(mode).startswith("mock") or not bs["model_ready"]
    try:
        host_apis = discover_host_apis(
            llm_cfg,
            include_dsh=bool(llm_cfg.get("use_dsh_credentials", True)),
            timeout=int(llm_cfg.get("validate_timeout_sec", 15)),
        )
    except Exception:  # noqa: BLE001
        host_apis = []
    env = env_summary()
    hint = (
        "未检测到可用 API，当前使用确定性 MockLLM（同一工具协议）。点击右上角“设置 / API”配置真实 LLM，或运行 python start.py。"
        if is_mock
        else f"当前使用真实 LLM：{llm_info.get('model')} @ {llm_info.get('base_url')}。"
    )
    return {
        "model": bs,
        "data": {"processed_ready": bs["data_ready"], "virtual_health_ready": bs["virtual_health_ready"]},
        "llm": {
            "mode": mode,
            "model": llm_info.get("model"),
            "base_url": llm_info.get("base_url"),
            "is_mock": is_mock,
            "hint": hint,
        },
        "env": env,
        "host_apis": host_apis,
        "providers": get_provider_presets(),
        "repo": str((CONFIG.get("project") or {}).get("github_repo") or (CONFIG.get("assets") or {}).get("github_repo") or ""),
        "bundle_url": str((CONFIG.get("assets") or {}).get("bundle_url") or ""),
        "setup_required": (not bs["model_ready"]) or (not bs["data_ready"]) or (is_mock and env.get("provider") != "mock"),
    }


def get_users() -> list[dict[str, Any]]:
    global USERS_CACHE
    if USERS_CACHE is not None:
        return USERS_CACHE
    agent = get_agent()
    surveys = agent.runtime.obs["surveys"]
    try:
        pd_table = pd.read_csv(ROOT / "data" / "processed" / "person_day.csv", parse_dates=["target_date"])
    except Exception:  # noqa: BLE001
        pd_table = None
    rows = []
    for pid, grp in surveys.groupby("pid"):
        dates = grp["target_date"]
        dmin, dmax = dates.min().date(), dates.max().date()
        target = dmax
        if pd_table is not None:
            psub = pd_table[(pd_table["pid"] == pid) & (pd_table["sleep_available"] == 1)]
            if len(psub):
                psub = psub.sort_values("target_date")
                for pref in ["2022-04-28", "2022-04-15"]:
                    m = psub[psub["target_date"] == pd.Timestamp(pref)]
                    if len(m):
                        target = m.iloc[0]["target_date"].date()
                        break
                else:
                    target = psub.iloc[-1]["target_date"].date()
        rows.append(
            {
                "user_id": str(pid),
                "min_date": str(dmin),
                "max_date": str(dmax),
                "n_days": int(len(grp)),
                "suggested_date": str(target),
            }
        )
    rows.sort(key=lambda r: (-r["n_days"], r["user_id"]))
    USERS_CACHE = rows
    return rows


def json_default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)


def model_summary() -> dict[str, Any]:
    try:
        card = json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))
        metrics = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
        selected = {}
        for t, info in metrics.get("targets", {}).items():
            sel = info["selected"]
            selected[t] = {
                "type": sel["type"],
                "known_user_test": sel["test"]["known_user_test"],
                "new_user_with_history": sel["test"]["new_user_with_history"],
                "new_user_cold_start": sel["test"]["new_user_cold_start"],
                "baselines_known_user_test": info.get("baselines", {}).get("known_user_test", {}),
                "validation": sel.get("validation", {}),
                "ridge_validation": info.get("candidates", {}).get("ridge", {}).get("validation", {}),
                "gbdt_validation": info.get("candidates", {}).get("gbdt", {}).get("validation", {}),
                "seed_stability": sel.get("seed_metrics", []),
            }
        return {
            "name": card.get("name"),
            "version": card.get("version"),
            "feature_count": card.get("feature_count"),
            "selected_models": selected,
            "limitations": card.get("limitations", []),
            "data": card.get("data", {}),
            "selection": card.get("selection"),
            "intervals": card.get("intervals"),
            "confidence": card.get("confidence"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def read_logs(limit: int = 80) -> dict[str, Any]:
    agent = get_agent()
    logger = agent.logger
    tool_logs = logger.read_tool_logs(limit=limit)
    events: list[dict[str, Any]] = []
    if logger.event_path.exists():
        for ln in logger.event_path.read_text(encoding="utf-8").splitlines()[-limit:]:
            try:
                events.append(json.loads(ln))
            except Exception:  # noqa: BLE001
                continue
    return {"tool_calls": tool_logs, "events": events, "paths": {"tool_calls": str(logger.path), "events": str(logger.event_path)}}


class Handler(BaseHTTPRequestHandler):
    server_version = "EnergyAgentUI/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if "api/" in (args[0] if args else ""):
            return
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    # ---------------- helpers ----------------
    def _send_json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False, default=json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self._send_json({"error": "not found"}, 404)
            return
        data = path.read_bytes()
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    # ---------------- GET ----------------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/":
                self._send_file(WEB_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                target = (WEB_DIR / rel).resolve()
                if WEB_DIR.resolve() not in target.parents:
                    self._send_json({"error": "forbidden"}, 403)
                    return
                self._send_file(target)
                return
            if path == "/api/health":
                agent = get_agent()
                llm_info = describe_llm(agent.llm)
                self._send_json(
                    {
                        "ok": True,
                        "llm_mode": agent.llm_mode,
                        "llm_model": llm_info.get("model"),
                        "llm_base_url": llm_info.get("base_url"),
                        "llm_is_mock": llm_info.get("is_mock"),
                        "model_version": agent.runtime.artifact.get("version"),
                        "users": len(get_users()),
                        "time": datetime.now().isoformat(timespec="seconds"),
                    }
                )
                return
            if path == "/api/meta":
                ui = CONFIG.get("ui", {})
                defaults = {
                    "user_id": ui.get("default_user"),
                    "current_date": ui.get("default_current_date"),
                    "target_date": ui.get("default_target_date"),
                    "city": ui.get("default_city"),
                    "wake_time": ui.get("default_wake_time"),
                    "bedtime": ui.get("default_bedtime"),
                    "available_start": ui.get("default_available_start", "08:00"),
                    "available_end": ui.get("default_available_end", "22:00"),
                }
                examples = [
                    "帮我预测一下今天的状态",
                    "帮我排一下今天的计划",
                    "今天天气怎么样？",
                    "我最近睡得怎么样？",
                    "明天有什么考试或校园活动吗？",
                    "我其实睡了7小时，现在很累，帮我重排一下",
                    "把跑步改到晚上",
                    "组会取消了，再帮我排一下",
                ]
                try:
                    agent = get_agent()
                except Exception as exc:  # noqa: BLE001
                    self._send_json(
                        {
                            "project": CONFIG.get("project", {}),
                            "defaults": defaults,
                            "llm_mode": "unavailable",
                            "llm_model": None,
                            "llm_base_url": None,
                            "llm_is_mock": True,
                            "llm_hint": f"模型尚未就绪（{type(exc).__name__}）。请在“设置 / API”里拉取模型包，或运行 python scripts/fetch_model.py。",
                            "users": [],
                            "model": {"error": f"{type(exc).__name__}: {exc}"},
                            "examples": examples,
                        }
                    )
                    return
                llm_info = describe_llm(agent.llm)
                is_mock = str(agent.llm_mode).startswith("mock")
                self._send_json(
                    {
                        "project": CONFIG.get("project", {}),
                        "defaults": defaults,
                        "llm_mode": agent.llm_mode,
                        "llm_model": llm_info.get("model"),
                        "llm_base_url": llm_info.get("base_url"),
                        "llm_is_mock": is_mock,
                        "llm_hint": (
                            "未检测到可用 API，当前使用确定性 MockLLM（走同一工具协议）。"
                            "点击右上角“设置 / API”配置，或运行 scripts/check_llm.py 查看 DEEPSEEK_API_KEY / 主机网关状态。"
                            if is_mock
                            else f"已自动检测并使用主机 API：{llm_info.get('model')} @ {llm_info.get('base_url')}。"
                            " 若 DEEPSEEK_API_KEY 无效，会自动尝试其他有效主机网关；不会打印或提交密钥。"
                        ),
                        "users": get_users(),
                        "model": model_summary(),
                        "examples": examples,
                    }
                )
                return
            if path == "/api/logs":
                qs = parse_qs(parsed.query)
                limit = int((qs.get("limit") or ["80"])[0])
                self._send_json(read_logs(limit=max(1, min(limit, 500))))
                return
            if path == "/api/users":
                self._send_json({"users": get_users()})
                return
            if path == "/api/setup":
                self._send_json(get_setup_status())
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            self._send_json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    # ---------------- POST ----------------
    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/reset":
                self._send_json({"session_id": "sess_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]})
                return
            if path == "/api/health-app":
                body = self._read_body()
                user_id = str(body.get("user_id") or "").strip() or CONFIG.get("ui", {}).get("default_user", "a48")
                target_date = str(body.get("target_date") or "").strip() or CONFIG.get("ui", {}).get("default_target_date", "2022-04-28")
                record_id = str(body.get("record_id") or "").strip() or None
                try:
                    out = read_health_app(user_id=user_id, target_date=target_date, record_id=record_id)
                    self._send_json(out)
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"error": getattr(exc, "message", str(exc))}, 400)
                return
            if path == "/api/setup/api":
                body = self._read_body()
                res = configure_llm(
                    provider=str(body.get("provider") or "auto"),
                    api_key=str(body.get("api_key") or ""),
                    base_url=str(body.get("base_url") or ""),
                    model=str(body.get("model") or ""),
                    timeout=int(CONFIG.get("llm", {}).get("validate_timeout_sec", 15)),
                )
                if not res.get("ok"):
                    self._send_json(res, 400)
                    return
                reload_agent()
                status = get_setup_status()
                self._send_json({"ok": True, "message": res.get("message"), "setup": status})
                return
            if path == "/api/setup/fetch-model":
                body = self._read_body()
                res = fetch_bundle(force=bool(body.get("force")), quiet=True)
                if not res.get("ok"):
                    self._send_json({"ok": False, "error": res.get("error"), "result": res}, 400)
                    return
                if not res.get("skipped"):
                    reload_agent()
                status = get_setup_status()
                self._send_json({"ok": True, "message": res.get("message"), "result": res, "setup": status})
                return
            if path == "/api/chat":
                body = self._read_body()
                message = str(body.get("message") or "").strip()
                if not message:
                    self._send_json({"error": "message 不能为空"}, 400)
                    return
                agent = get_agent()
                session_id = str(body.get("session_id") or "").strip() or None
                user_id = str(body.get("user_id") or "").strip() or None
                current_date = str(body.get("current_date") or "").strip() or None
                target_date = str(body.get("target_date") or "").strip() or None
                structured = body.get("structured") or {}
                if not isinstance(structured, dict):
                    structured = {}
                # If the browser switched users without resetting, start a fresh session.
                if session_id and user_id and agent.persist:
                    existing = agent.store.load_session(session_id)
                    if existing and existing.get("_user_id") and existing["_user_id"] != user_id:
                        session_id = "sess_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
                with AGENT_LOCK:
                    result = agent.run(
                        message,
                        session_id=session_id,
                        user_id=user_id,
                        current_date=current_date,
                        target_date=target_date,
                        structured=structured,
                    )
                result["server_time"] = datetime.now().isoformat(timespec="seconds")
                self._send_json(result)
                return
            self._send_json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=CONFIG.get("ui", {}).get("host", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(CONFIG.get("ui", {}).get("port", 8501)))
    args = parser.parse_args()
    agent = get_agent()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("=" * 72)
    print("  大学生精力预测与个性化日程规划智能体")
    print(f"  UI:    http://{args.host}:{args.port}")
    print(f"  LLM:   {agent.llm_mode}")
    print(f"  Model: {agent.runtime.artifact.get('version')}  |  users: {len(get_users())}")
    print("  Ctrl+C to stop")
    print("=" * 72)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
