"""SQLite persistence for predictions, feedback, sessions and plans."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "agent.db"


class Store:
    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        with self._lock:
            c = self._conn.cursor()
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    user_id TEXT,
                    target_date TEXT,
                    decision_time TEXT,
                    model_version TEXT,
                    output_json TEXT,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id TEXT,
                    user_id TEXT,
                    feedback_json TEXT,
                    source TEXT,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    state_json TEXT,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    role TEXT,
                    content TEXT,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    target_date TEXT,
                    plan_json TEXT,
                    created_at TEXT
                );
                """
            )
            self._conn.commit()

    @staticmethod
    def now() -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S%z")

    # ---------------- sessions / messages ----------------
    def load_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if not row:
            return None
        try:
            state = json.loads(row["state_json"])
        except Exception:  # noqa: BLE001
            state = {}
        state["_user_id"] = row["user_id"]
        return state

    def save_session(self, session_id: str, user_id: str, state: dict[str, Any]) -> None:
        clean = {k: v for k, v in state.items() if not k.startswith("_")}
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions(session_id,user_id,state_json,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET user_id=excluded.user_id,state_json=excluded.state_json,updated_at=excluded.updated_at",
                (session_id, user_id, json.dumps(clean, ensure_ascii=False, default=str), self.now()),
            )
            self._conn.commit()

    def append_message(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages(session_id,role,content,created_at) VALUES(?,?,?,?)",
                (session_id, role, content[:8000], self.now()),
            )
            self._conn.commit()

    def get_messages(self, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role,content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, limit)
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    # ---------------- predictions / feedback / plans ----------------
    def save_prediction(self, prediction: dict[str, Any], session_id: str) -> str:
        pid = prediction["prediction_id"]
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO predictions(prediction_id,session_id,user_id,target_date,decision_time,model_version,output_json,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (
                    pid,
                    session_id,
                    prediction.get("user_id"),
                    prediction.get("target_date"),
                    prediction.get("decision_time"),
                    prediction.get("model_version"),
                    json.dumps(prediction, ensure_ascii=False, default=str),
                    self.now(),
                ),
            )
            self._conn.commit()
        return pid

    def get_prediction(self, prediction_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM predictions WHERE prediction_id=?", (prediction_id,)).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["output_json"])
        except Exception:  # noqa: BLE001
            return None

    def get_latest_prediction(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT output_json FROM predictions WHERE session_id=? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["output_json"])
        except Exception:  # noqa: BLE001
            return None

    def next_prediction_id(self, user_id: str, target_date: str) -> str:
        compact = target_date.replace("-", "")
        prefix = f"pred_{compact}_{user_id}_"
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM predictions WHERE prediction_id LIKE ?", (prefix + "%",)
            ).fetchone()
        return f"{prefix}{int(row['n']) + 1:03d}"

    def save_feedback(self, prediction_id: str | None, user_id: str, feedback: dict[str, Any], source: str = "user") -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO feedback(prediction_id,user_id,feedback_json,source,created_at) VALUES(?,?,?,?,?)",
                (prediction_id, user_id, json.dumps(feedback, ensure_ascii=False, default=str), source, self.now()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_feedback(self, prediction_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT feedback_json,source,created_at FROM feedback WHERE prediction_id=? ORDER BY id", (prediction_id,)
            ).fetchall()
        out = []
        for r in rows:
            try:
                d = json.loads(r["feedback_json"])
            except Exception:  # noqa: BLE001
                d = {}
            d["_source"] = r["source"]
            d["_created_at"] = r["created_at"]
            out.append(d)
        return out

    def save_plan(self, session_id: str, target_date: str, plan: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO plans(session_id,target_date,plan_json,created_at) VALUES(?,?,?,?)",
                (session_id, target_date, json.dumps(plan, ensure_ascii=False, default=str), self.now()),
            )
            self._conn.commit()

    def task_history_minutes(self, title: str) -> float | None:
        """Median scheduled duration of a similar task in previous plans (if any)."""
        key = (title or "").strip()
        if not key:
            return None
        with self._lock:
            rows = self._conn.execute("SELECT plan_json FROM plans ORDER BY id DESC LIMIT 80").fetchall()
        durations: list[float] = []
        for r in rows:
            try:
                plan = json.loads(r["plan_json"])
            except Exception:  # noqa: BLE001
                continue
            for item in plan.get("schedule", []):
                if item.get("type") != "task":
                    continue
                t = str(item.get("title", ""))
                t = t.split("（")[0].strip()
                if t == key or key in t or t in key:
                    durations.append(float(item.get("duration_minutes", 0)))
        if not durations:
            return None
        durations.sort()
        mid = len(durations) // 2
        return durations[mid] if len(durations) % 2 else (durations[mid - 1] + durations[mid]) / 2.0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
