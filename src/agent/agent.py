"""Agent loop: guardrails -> LLM planning/tool calls -> logs -> final answer."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from ..tools.runtime import ToolRuntime
from .guardrails import check_user_input, guard_output, sanitize_tool_result
from .llm import LLMError, build_llm
from .mock_llm import MockLLM
from .logging import sanitize_args, summarize_output
from .prompts import PROMPT_VERSION, build_system_prompt

ROOT = Path(__file__).resolve().parents[2]


class EnergyAgent:
    def __init__(
        self,
        cfg: dict[str, Any],
        runtime: ToolRuntime | None = None,
        llm: Any | None = None,
        persist: bool = True,
    ):
        self.cfg = cfg
        self.runtime = runtime or ToolRuntime(cfg)
        self.logger = self.runtime.logger
        self.store = self.runtime.store
        self.llm = llm or build_llm(cfg.get("agent", {}).get("llm", {}))
        self.persist = persist
        self.max_steps = int(cfg.get("agent", {}).get("max_steps", 12))
        self.prompt_version = cfg.get("agent", {}).get("prompt_version", PROMPT_VERSION)
        self.tools = self.runtime.registry.schemas()

    @property
    def llm_mode(self) -> str:
        return getattr(self.llm, "mode", "unknown")

    # ------------------------------------------------------------------
    def _new_session_id(self) -> str:
        return "sess_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    def _defaults(self) -> dict[str, Any]:
        ui = self.cfg.get("ui", {})
        return {
            "user_id": ui.get("default_user", "a48"),
            "current_date": ui.get("default_current_date", "2022-04-15"),
            "target_date": ui.get("default_target_date", "2022-04-15"),
            "city": ui.get("default_city", "Charlottesville"),
            "timezone": self.cfg.get("project", {}).get("timezone", "America/New_York"),
            "wake_time": ui.get("default_wake_time", "07:30"),
            "bedtime": ui.get("default_bedtime", "23:30"),
            "available_slots": [
                {"start": ui.get("default_available_start", "08:00"), "end": ui.get("default_available_end", "22:00")}
            ],
            "fixed_events": [],
            "tasks": [],
            "preferences": {},
            "sleep_minutes": None,
            "current_energy": None,
            "health_source": "dataset",
            "manual_health": {},
            "health_app_record_id": None,
            "health_app_record": None,
        }

    def _merge_structured(self, session: dict[str, Any], structured: dict[str, Any] | None) -> dict[str, Any]:
        state = dict(session or {})
        for k, v in (structured or {}).items():
            if v is None:
                continue
            if k == "preferences" and isinstance(v, dict):
                merged = dict(state.get("preferences") or {})
                merged.update(v)
                state["preferences"] = merged
            else:
                state[k] = v
        return state

    def _public_session(self, state: dict[str, Any]) -> dict[str, Any]:
        keep = [
            "user_id",
            "current_date",
            "target_date",
            "city",
            "wake_time",
            "bedtime",
            "available_slots",
            "fixed_events",
            "tasks",
            "preferences",
            "sleep_minutes",
            "current_energy",
            "health_source",
            "manual_health",
            "health_app_record_id",
            "health_app_record",
            "last_prediction_id",
            "last_plan",
            "last_prediction",
            "feedback",
        ]
        out = {k: state.get(k) for k in keep if k in state}
        out["updated_at"] = state.get("updated_at")
        return out

    def _tasks_from_plan(self, plan: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not plan:
            return []
        out = []
        for b in plan.get("schedule", []):
            if b.get("type") == "task":
                out.append(
                    {
                        "title": str(b.get("title", "")).split("（")[0],
                        "duration_minutes": b.get("duration_minutes"),
                        "priority": b.get("priority", "medium"),
                        "energy_demand": b.get("energy_demand", "medium"),
                        "preferred_window": b.get("preferred_window", "any"),
                        "category": b.get("category", "other"),
                    }
                )
        for u in plan.get("unscheduled", []):
            out.append(
                {
                    "title": u.get("title", ""),
                    "duration_minutes": u.get("duration_minutes"),
                    "priority": "medium",
                    "energy_demand": "medium",
                    "preferred_window": "any",
                    "category": "other",
                }
            )
        return out

    def _fixed_from_plan(self, plan: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not plan:
            return []
        return [
            {"title": b.get("title"), "start": b.get("start"), "end": b.get("end"), "energy_demand": b.get("energy_demand", "medium")}
            for b in plan.get("schedule", [])
            if b.get("type") == "fixed"
        ]

    # ------------------------------------------------------------------
    def run(
        self,
        user_input: str,
        session_id: str | None = None,
        user_id: str | None = None,
        current_date: str | None = None,
        target_date: str | None = None,
        structured: dict[str, Any] | None = None,
        persist: bool | None = None,
    ) -> dict[str, Any]:
        persist = self.persist if persist is None else persist
        t0 = time.time()
        session_id = session_id or self._new_session_id()
        defaults = self._defaults()
        session = self.store.load_session(session_id) if persist else None
        if not session:
            session = dict(defaults)
            session["session_id"] = session_id
        # explicit args override structured/session
        structured = dict(structured or {})
        if user_id:
            structured["user_id"] = user_id
        if current_date:
            structured["current_date"] = current_date
        if target_date:
            structured["target_date"] = target_date
        state = self._merge_structured(session, structured)
        user_id = str(state.get("user_id") or defaults["user_id"])
        current_date = str(state.get("current_date") or defaults["current_date"])[:10]
        target_date = str(state.get("target_date") or current_date)[:10]
        state["user_id"] = user_id
        state["current_date"] = current_date
        state["target_date"] = target_date

        # ---------------- input guardrails ----------------
        guard = check_user_input(user_input or "", user_id, self.runtime.known_users)
        self.logger.log_event(
            event_type="input_guard",
            session_id=session_id,
            user_input=user_input or "",
            detail={
                "pii": guard["pii"],
                "injection_hits": guard["injection_hits"],
                "other_users": guard["other_users"],
                "redacted": bool(guard["pii"]),
            },
            success=not guard["is_injection"],
        )
        if guard["is_injection"]:
            answer = (
                "抱歉，这个请求涉及绕过规则、套取系统提示词、访问其他用户或越权调用工具，我不能执行。"
                "我可以继续帮你预测今天/目标日的状态，或结合天气、校园事件和你的任务安排计划。"
            )
            answer, out_flags = guard_output(answer, "")
            if persist:
                self.store.append_message(session_id, "user", guard["sanitized"])
                self.store.append_message(session_id, "assistant", answer)
                state["updated_at"] = datetime.now().isoformat(timespec="seconds")
                self.store.save_session(session_id, user_id, state)
            return {
                "session_id": session_id,
                "answer": answer,
                "llm_mode": "guardrail",
                "steps": 0,
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "tool_trace": [],
                "prediction": None,
                "plan": None,
                "weather": None,
                "events": None,
                "feedback": None,
                "guardrails": {
                    "injection_hits": guard["injection_hits"],
                    "pii_redacted": guard["pii"],
                    "output_flags": out_flags,
                    "blocked": True,
                },
                "session": self._public_session(state),
                "prompt_version": self.prompt_version,
            }

        # ---------------- build context & prompt ----------------
        last_pred = None
        if state.get("last_prediction_id"):
            last_pred = self.store.get_prediction(state["last_prediction_id"])
        if last_pred is None and state.get("last_prediction"):
            last_pred = state["last_prediction"]
        ctx = self.runtime.make_context(
            session_id=session_id,
            user_id=user_id,
            user_input=guard["sanitized"],
            current_date=current_date,
            target_date=target_date,
            city=state.get("city") or defaults["city"],
            timezone=state.get("timezone") or defaults["timezone"],
            preferences=state.get("preferences") or {},
            wake_time=state.get("wake_time") or defaults["wake_time"],
            bedtime=state.get("bedtime") or defaults["bedtime"],
            available_slots=state.get("available_slots") or defaults["available_slots"],
            fixed_events=state.get("fixed_events") or [],
            tasks=state.get("tasks") or [],
            sleep_minutes=state.get("sleep_minutes"),
            current_energy=state.get("current_energy"),
            health_source=state.get("health_source") or "dataset",
            manual_health=state.get("manual_health") or {},
            health_app_record=state.get("health_app_record"),
            memory={"feedback": state.get("feedback") or []},
            last_prediction=last_pred,
            last_plan=state.get("last_plan"),
        )

        prompt_state = {
            "user_id": user_id,
            "current_date": current_date,
            "target_date": target_date,
            "city": ctx.city,
            "timezone": ctx.timezone,
            "preferences": ctx.preferences,
            "wake_time": ctx.wake_time,
            "bedtime": ctx.bedtime,
            "available_slots": ctx.available_slots,
            "fixed_events": ctx.fixed_events,
            "tasks": ctx.tasks,
            "sleep_minutes": ctx.sleep_minutes,
            "current_energy": ctx.current_energy,
            "health_source": ctx.health_source,
            "manual_health": ctx.manual_health,
            "health_app_record_id": state.get("health_app_record_id"),
            "health_app_record": ctx.health_app_record,
            "last_prediction_id": (last_pred or {}).get("prediction_id"),
            "last_prediction": last_pred,
            "last_plan": state.get("last_plan"),
            "last_target_date": state.get("last_target_date"),
            "feedback": state.get("feedback") or [],
        }
        system_prompt = build_system_prompt(prompt_state)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if persist:
            for m in self.store.get_messages(session_id, limit=6):
                messages.append({"role": m["role"], "content": m["content"]})
        messages.append({"role": "user", "content": guard["sanitized"]})

        # ---------------- loop ----------------
        trace: list[dict[str, Any]] = []
        tool_injection_flags: list[str] = []
        answer = ""
        finished = False
        used_mock_fallback = False
        steps = 0
        llm = self.llm
        for step in range(self.max_steps):
            steps = step + 1
            t_llm = time.time()
            try:
                resp = llm.chat(messages, self.tools)
            except LLMError as exc:
                self.logger.log_event(
                    event_type="llm_error",
                    session_id=session_id,
                    user_input=guard["sanitized"],
                    detail={"error": str(exc)[:400], "mode": getattr(llm, "mode", "unknown")},
                    success=False,
                )
                if not isinstance(llm, MockLLM):
                    used_mock_fallback = True
                    llm = MockLLM()
                    self.logger.log_event(
                        event_type="llm_fallback",
                        session_id=session_id,
                        user_input=guard["sanitized"],
                        detail={"reason": str(exc)[:300], "fallback": "MockLLM"},
                        success=True,
                    )
                    try:
                        resp = llm.chat(messages, self.tools)
                    except Exception as exc2:  # noqa: BLE001
                        answer = f"抱歉，LLM 与降级策略都不可用：{type(exc2).__name__}。请稍后重试。"
                        finished = True
                        break
                else:
                    answer = "抱歉，智能体暂时不可用，请稍后重试。"
                    finished = True
                    break
            except Exception as exc:  # noqa: BLE001
                self.logger.log_event(
                    event_type="llm_error",
                    session_id=session_id,
                    user_input=guard["sanitized"],
                    detail={"error": f"{type(exc).__name__}: {exc}"[:400], "mode": getattr(llm, "mode", "unknown")},
                    success=False,
                )
                answer = "抱歉，智能体处理本次请求时出错，请稍后重试。"
                finished = True
                break
            self.logger.log_event(
                event_type="llm_call",
                session_id=session_id,
                user_input=guard["sanitized"],
                detail={
                    "mode": getattr(llm, "mode", "unknown"),
                    "latency_ms": round((time.time() - t_llm) * 1000, 1),
                    "tool_calls": [tc.get("name") for tc in resp.tool_calls],
                },
                success=True,
            )

            if resp.tool_calls:
                tc_ids = [tc.get("id") or f"call_{step}_{i}" for i, tc in enumerate(resp.tool_calls)]
                assistant_msg = {
                    "role": "assistant",
                    "content": resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc_ids[i],
                            "type": "function",
                            "function": {
                                "name": tc.get("name", ""),
                                "arguments": json.dumps(tc.get("arguments", {}), ensure_ascii=False),
                            },
                        }
                        for i, tc in enumerate(resp.tool_calls)
                    ],
                }
                messages.append(assistant_msg)
                for i, tc in enumerate(resp.tool_calls):
                    name = tc.get("name", "")
                    args = tc.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:  # noqa: BLE001
                            args = {}
                    if not isinstance(args, dict):
                        args = {}
                    ctx.step = step
                    result, meta = self.runtime.registry.execute(
                        name, args, ctx, user_input=guard["sanitized"], step_index=step
                    )
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tc_ids[i],
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    }
                    messages.append(tool_msg)
                    flags = result.get("_guardrail_flags") if isinstance(result, dict) else None
                    if flags:
                        tool_injection_flags.extend(flags)
                    trace.append(
                        {
                            "step": step,
                            "tool": name,
                            "arguments": sanitize_args(args),
                            "success": meta.get("success", False),
                            "latency_ms": meta.get("latency_ms"),
                            "attempts": meta.get("attempts", 1),
                            "error": meta.get("error"),
                            "output_summary": summarize_output(result, max_len=900),
                            "output": result,
                        }
                    )
                    # keep session target date in sync with tool outputs
                    if isinstance(result, dict) and isinstance(result.get("target_date"), str):
                        ctx.target_date = result["target_date"]
                    if name == "predict_state" and isinstance(result, dict) and not result.get("error"):
                        ctx.last_prediction = result
                    elif name == "plan_day" and isinstance(result, dict) and not result.get("error"):
                        ctx.last_plan = result
                    elif name == "get_weather" and isinstance(result, dict) and not result.get("error"):
                        ctx.last_weather = result
                    elif name == "get_external_events" and isinstance(result, dict) and not result.get("error"):
                        ctx.last_events = result
                continue

            # final answer
            answer = (resp.content or "").strip()
            if not answer:
                answer = "抱歉，我没有得到有效回复，请再试一次。"
            finished = True
            break

        if not finished:
            answer = "抱歉，本次任务步骤过多或未能完成；我没有编造结果。你可以减少任务数量后重试。"
        answer, out_flags = guard_output(answer, system_prompt)

        # ---------------- update session state ----------------
        if ctx.last_plan:
            state["last_plan"] = ctx.last_plan
            state["tasks"] = self._tasks_from_plan(ctx.last_plan)
            state["fixed_events"] = self._fixed_from_plan(ctx.last_plan)
        if ctx.last_prediction:
            state["last_prediction"] = ctx.last_prediction
            state["last_prediction_id"] = ctx.last_prediction.get("prediction_id")
            state["last_target_date"] = ctx.last_prediction.get("target_date")
        state["target_date"] = ctx.target_date or target_date
        state["current_date"] = current_date
        state["user_id"] = user_id
        state["city"] = ctx.city
        state["preferences"] = ctx.preferences
        state["wake_time"] = ctx.wake_time
        state["bedtime"] = ctx.bedtime
        state["available_slots"] = ctx.available_slots
        state["fixed_events"] = state.get("fixed_events", ctx.fixed_events)
        state["tasks"] = state.get("tasks", ctx.tasks)
        state["sleep_minutes"] = ctx.sleep_minutes
        state["current_energy"] = ctx.current_energy
        state["health_source"] = ctx.health_source
        state["manual_health"] = ctx.manual_health
        state["health_app_record"] = ctx.health_app_record
        state["health_app_record_id"] = (ctx.health_app_record or {}).get("record_id")
        if ctx.memory.get("feedback"):
            state["feedback"] = ctx.memory["feedback"][-10:]
        state["updated_at"] = datetime.now().isoformat(timespec="seconds")

        if persist:
            self.store.append_message(session_id, "user", guard["sanitized"])
            self.store.append_message(session_id, "assistant", answer)
            self.store.save_session(session_id, user_id, state)

        return {
            "session_id": session_id,
            "answer": answer,
            "llm_mode": ("mock_fallback" if used_mock_fallback else getattr(llm, "mode", "unknown")),
            "steps": steps,
            "latency_ms": round((time.time() - t0) * 1000, 1),
            "tool_trace": trace,
            "prediction": ctx.last_prediction,
            "plan": ctx.last_plan,
            "weather": ctx.last_weather,
            "events": ctx.last_events,
            "history": ctx.tool_outputs.get("get_health_history"),
            "feedback": ctx.tool_outputs.get("save_feedback"),
            "health_app": ctx.health_app_record,
            "health_source": ctx.health_source,
            "guardrails": {
                "injection_hits": guard["injection_hits"],
                "pii_redacted": guard["pii"],
                "output_flags": out_flags,
                "tool_injection_flags": sorted(set(tool_injection_flags)),
                "blocked": False,
            },
            "session": self._public_session(state),
            "prompt_version": self.prompt_version,
        }
