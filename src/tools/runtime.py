"""Tool runtime: binds data/model/store to the eight whitelisted tools."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ..agent.logging import ToolLogger
from ..data import loaders
from .context import ToolContext, get_context, get_health_history
from .errors import ValidationError
from .events import get_external_events
from .feedback import save_feedback
from .health_app import read_health_app
from .model_tool import predict_state
from .planner import estimate_task, plan_day
from .registry import ToolRegistry
from .weather import get_weather

ROOT = Path(__file__).resolve().parents[2]


class ToolRuntime:
    def __init__(self, cfg: dict[str, Any], logger: ToolLogger | None = None, obs: dict[str, Any] | None = None, artifact: dict[str, Any] | None = None, store: Any = None):
        self.cfg = cfg
        self.logger = logger or ToolLogger(ROOT / "logs" / "tool_calls.jsonl", ROOT / "logs" / "events.jsonl")
        self.obs = obs or loaders.load_processed_observations(ROOT / "data" / "processed")
        self.artifact = artifact or joblib.load(ROOT / "models" / "state_model.joblib")
        if store is None:
            from ..store.db import Store

            store = Store(ROOT / "data" / "agent.db")
        self.store = store
        self.known_users = sorted(set(self.obs["surveys"]["pid"].unique()) | set(self.obs["sleep"]["pid"].unique()))
        self.registry = ToolRegistry(self._handlers(), self.logger, cfg.get("agent", {}))
        self._planner_cfg = cfg.get("planner", {})

    def _handlers(self):
        def h_context(args, ctx):
            return get_context(args, ctx)

        def h_history(args, ctx):
            return get_health_history(args, ctx, self.obs)

        def h_weather(args, ctx):
            target = args.get("target_date") or ctx.target_date
            city = args.get("city") or ctx.city
            out = get_weather(city, target, obs=self.obs, cfg=self.cfg.get("weather", {}))
            ctx.last_weather = out
            ctx.tool_outputs["get_weather"] = out
            return out

        def h_events(args, ctx):
            target = args.get("target_date") or ctx.target_date
            out = get_external_events(target, self.obs, planned_events=ctx.fixed_events)
            ctx.last_events = out
            ctx.tool_outputs["get_external_events"] = out
            return out

        def h_health_app(args, ctx):
            user_id = str(args.get("user_id") or ctx.user_id)
            if user_id != ctx.user_id:
                raise ValidationError("只能读取当前授权用户的健康App数据。", code="unauthorized_user")
            target = args.get("target_date") or ctx.target_date
            out = read_health_app(user_id=user_id, target_date=target, record_id=args.get("record_id"))
            ctx.health_app_record = out
            ctx.tool_outputs["get_health_app_data"] = out
            return out

        def h_predict(args, ctx):
            return predict_state(args, ctx, self.obs, self.artifact, self.store, self.cfg)

        def h_estimate(args, ctx):
            user_id = args.get("user_id") or ctx.user_id
            if user_id != ctx.user_id:
                raise ValidationError("只能处理当前授权用户的任务。", code="unauthorized_user")
            title = args.get("task", "")
            history = self.store.task_history_minutes(title)
            out = estimate_task(
                task=title,
                category=args.get("category"),
                duration_minutes=args.get("duration_minutes"),
                energy_demand=args.get("energy_demand"),
                priority=args.get("priority"),
                llm_initial_minutes=args.get("llm_initial_minutes"),
                history_minutes=history,
                source_text=ctx.user_input,
            )
            ctx.estimated_tasks.append(out)
            ctx.tool_outputs.setdefault("estimate_task", []).append(out)
            return out

        def h_plan(args, ctx):
            target = args.get("target_date") or ctx.target_date
            pred_state = args.get("predicted_state")
            if not pred_state and ctx.last_prediction:
                pred_state = {k: v.get("score") for k, v in ctx.last_prediction.get("predictions", {}).items()}
            current_energy = args.get("current_energy") or ctx.current_energy
            sleep_minutes = args.get("sleep_minutes", ctx.sleep_minutes)
            prefs = dict(ctx.preferences or {})
            prefs.update(args.get("preferences") or {})
            fixed = args.get("fixed_events") if args.get("fixed_events") is not None else ctx.fixed_events
            slots = args.get("available_slots") if args.get("available_slots") is not None else ctx.available_slots
            out = plan_day(
                target_date=target,
                wake_time=args.get("wake_time") or ctx.wake_time,
                bedtime=args.get("bedtime") or ctx.bedtime,
                available_slots=slots,
                fixed_events=fixed,
                tasks=args.get("tasks") or [],
                preferences=prefs,
                predicted_state=pred_state,
                current_energy=current_energy,
                sleep_minutes=sleep_minutes,
                config=self._planner_cfg,
            )
            ctx.last_plan = out
            ctx.tool_outputs["plan_day"] = out
            self.store.save_plan(ctx.session_id, target, out)
            return out

        def h_feedback(args, ctx):
            return save_feedback(args, ctx, self.store)

        return {
            "get_context": h_context,
            "get_health_history": h_history,
            "get_weather": h_weather,
            "get_external_events": h_events,
            "get_health_app_data": h_health_app,
            "predict_state": h_predict,
            "estimate_task": h_estimate,
            "plan_day": h_plan,
            "save_feedback": h_feedback,
        }

    def make_context(self, **kwargs) -> ToolContext:
        base = dict(
            session_id=kwargs.get("session_id", "default"),
            user_id=kwargs.get("user_id", "a48"),
            user_input=kwargs.get("user_input", ""),
            current_date=kwargs.get("current_date", "2022-04-15"),
            target_date=kwargs.get("target_date", kwargs.get("current_date", "2022-04-15")),
            city=kwargs.get("city", "Charlottesville"),
            timezone=kwargs.get("timezone", "America/New_York"),
            known_users=self.known_users,
        )
        for k in [
            "preferences",
            "wake_time",
            "bedtime",
            "available_slots",
            "fixed_events",
            "tasks",
            "sleep_minutes",
            "current_energy",
            "health_source",
            "manual_health",
            "health_app_record",
            "memory",
            "last_prediction",
            "last_plan",
        ]:
            if kwargs.get(k) is not None:
                base[k] = kwargs[k]
        return ToolContext(**base)
