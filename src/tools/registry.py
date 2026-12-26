"""Tool schemas, whitelist, JSON-schema validation and retrying dispatcher."""
from __future__ import annotations

import concurrent.futures as futures
import json
import time
from datetime import date, datetime
from typing import Any, Callable

from ..agent.guardrails import sanitize_tool_result
from ..agent.logging import ToolLogger
from .errors import ToolError, ValidationError

# ---------------------------------------------------------------------------
# OpenAI-compatible tool schemas (also used as the single source of truth for
# the whitelist and for argument validation).
# ---------------------------------------------------------------------------
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_context",
            "description": "读取当前会话的授权用户、当前日期、目标日、城市、偏好、起床/就寝时间、任务与缺失项。只读当前用户，不读未来数据。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_health_history",
            "description": "读取目标日之前（不含目标日问卷标签）的近期健康/行为摘要：历史问卷、主睡眠、步数、静息心率。只读当前授权用户。",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "当前授权用户ID（必须是会话用户）"},
                    "target_date": {"type": "string", "format": "date", "description": "目标日 YYYY-MM-DD"},
                    "days": {"type": "integer", "minimum": 1, "maximum": 14, "description": "回看天数，默认7"},
                },
                "required": ["user_id", "target_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取目标日09:00小时天气与前一日日级天气（温度°C、降水mm、风速km/h、湿度、云量、天气码）。数据集日期用存档天气；实时日期用Open-Meteo。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，默认Charlottesville"},
                    "target_date": {"type": "string", "format": "date", "description": "目标日 YYYY-MM-DD"},
                },
                "required": ["target_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_external_events",
            "description": "获取目标日的校园日历事件（考试/假期/停课等，可提前获知）与截至前一日的疫情滞后指标；不返回未来数据。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_date": {"type": "string", "format": "date", "description": "目标日 YYYY-MM-DD"},
                },
                "required": ["target_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_health_app_data",
            "description": "模拟读取健康App：从 data/virtual_health/health_records.csv 随机读取当前用户/目标日的模拟生理数据（睡眠、静息心率、步数等）。仅当 health_source=health_app 时使用；返回 health_context 供 predict_state 使用。数据是模拟的，不用于训练。",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "当前授权用户ID"},
                    "target_date": {"type": "string", "format": "date", "description": "目标日 YYYY-MM-DD"},
                    "record_id": {"type": "string", "description": "可选；UI预览时传入，保证与预览记录一致；不传则随机读取"},
                },
                "required": ["user_id", "target_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_state",
            "description": "调用自训练模型，返回目标日09:00的睡眠质量、体力精力、认知精力预测（分数、80%区间、置信度、关联因素、缺失项）。工具内部构建特征；不接收目标日问卷标签；分数只能来自本工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "当前授权用户ID"},
                    "target_date": {"type": "string", "format": "date", "description": "目标日 YYYY-MM-DD"},
                    "decision_time": {"type": "string", "format": "date-time", "description": "必须为目标日 09:00:00（本地时间）"},
                    "runtime_context": {
                        "type": "object",
                        "description": "生理数据覆盖：sleep_last_night_minutes、sleep_efficiency、resting_hr、steps_prev_day_total、steps_today_until_T、source（user_report/manual/health_app）、health_app_record_id。仅这些字段会用于模型；其他字段进入 ignored_context。",
                    },
                    "history_ref": {"type": "string", "description": "可选，历史摘要引用"},
                    "weather_ref": {"type": "string", "description": "可选，get_weather返回的weather_ref"},
                    "events_ref": {"type": "string", "description": "可选，事件引用"},
                },
                "required": ["user_id", "target_date", "decision_time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_task",
            "description": "估算任务时长与负荷。来源优先级：用户给定 > 历史 > 活动模板 > LLM初值；工具会校验并限制在5–240分钟。LLM不得自己手算时长。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "任务标题"},
                    "category": {"type": "string", "enum": ["study", "assignment", "reading", "class", "meeting", "exercise", "social", "rest", "meal", "commute", "sleep_prep", "other"]},
                    "duration_minutes": {"type": "integer", "minimum": 5, "maximum": 240, "description": "用户明确给出的时长（最高优先级）"},
                    "energy_demand": {"type": "string", "enum": ["low", "medium", "high"]},
                    "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                    "llm_initial_minutes": {"type": "integer", "minimum": 5, "maximum": 240, "description": "仅当无用户值/历史/模板时的初始猜测"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_day",
            "description": "确定性排程：根据目标日状态、固定事件、可用时段、任务时长/优先级/负荷、偏好，输出时间块、冲突、未排入任务、警告与备选。LLM不得自己算时间；必须先调用estimate_task得到时长，并在需要状态时先调用predict_state。tasks 必须至少 1 项；用户没有给出任何任务时不要调用本工具，应先追问任务。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_date": {"type": "string", "format": "date"},
                    "wake_time": {"type": "string", "description": "起床时间 HH:MM，默认07:30"},
                    "bedtime": {"type": "string", "description": "就寝时间 HH:MM，默认23:30"},
                    "available_slots": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"start": {"type": "string"}, "end": {"type": "string"}}, "required": ["start", "end"]},
                    },
                    "fixed_events": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"title": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}, "energy_demand": {"type": "string"}}, "required": ["title", "start", "end"]},
                    },
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "duration_minutes": {"type": "integer", "minimum": 5, "maximum": 480},
                                "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                                "energy_demand": {"type": "string", "enum": ["low", "medium", "high"]},
                                "preferred_window": {"type": "string", "enum": ["morning", "afternoon", "evening", "any"]},
                                "category": {"type": "string"},
                            },
                            "required": ["title", "duration_minutes"],
                        },
                    },
                    "preferences": {"type": "object"},
                    "predicted_state": {"type": "object"},
                    "current_energy": {"type": "string", "enum": ["low", "medium", "high"]},
                    "sleep_minutes": {"type": "number"},
                },
                "required": ["target_date", "tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_feedback",
            "description": "保存用户对预测的纠正/反馈；不覆盖原预测；只写当前授权用户。用户回答校准问题或纠正睡眠/当前状态时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "prediction_id": {"type": "string", "description": "predict_state 返回的 prediction_id"},
                    "feedback": {
                        "type": "object",
                        "description": "可含 corrected_sleep_quality/corrected_physical_energy/corrected_cognitive_energy (1-5)、sleep_minutes (0-900)、current_energy (low/medium/high)、note",
                    },
                    "timestamp": {"type": "string", "format": "date-time"},
                    "source": {"type": "string", "description": "user 或 calibration"},
                },
                "required": ["prediction_id", "feedback"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SCHEMAS]
SCHEMA_BY_NAME = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    return True


def validate_value(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    t = schema.get("type")
    if t and not _type_ok(value, t):
        raise ValidationError(f"{path} 应为 {t}，实际为 {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValidationError(f"{path} 必须是 {schema['enum']} 之一")
    if isinstance(value, str):
        if schema.get("format") == "date":
            try:
                date.fromisoformat(value[:10])
            except Exception:  # noqa: BLE001
                raise ValidationError(f"{path} 必须是 YYYY-MM-DD 日期")
        if schema.get("format") == "date-time":
            try:
                datetime.fromisoformat(value.replace("Z", "+00:00"))
            except Exception:  # noqa: BLE001
                raise ValidationError(f"{path} 必须是 ISO8601 日期时间")
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ValidationError(f"{path} 长度过短")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValidationError(f"{path} 不能小于 {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValidationError(f"{path} 不能大于 {schema['maximum']}")
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                raise ValidationError(f"{path}.{req} 必填")
        props = schema.get("properties", {})
        for k, v in value.items():
            if k in props:
                validate_value(v, props[k], f"{path}.{k}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            validate_value(item, schema["items"], f"{path}[{i}]")


def validate_args(name: str, args: dict[str, Any]) -> None:
    if name not in SCHEMA_BY_NAME:
        raise ValidationError(f"工具 {name} 不在白名单中", code="tool_not_whitelisted")
    if not isinstance(args, dict):
        raise ValidationError("工具参数必须是 JSON 对象")
    validate_value(args, SCHEMA_BY_NAME[name], path=name)


class ToolRegistry:
    def __init__(
        self,
        handlers: dict[str, Callable[[dict[str, Any], Any], Any]],
        logger: ToolLogger,
        cfg: dict[str, Any] | None = None,
    ):
        self.handlers = handlers
        self.logger = logger
        self.cfg = cfg or {}
        self.max_retries = int(self.cfg.get("max_retries", 1))
        self.timeout = float(self.cfg.get("tool_timeout_sec", 20))
        self.prompt_version = self.cfg.get("prompt_version", "agent_prompt_v1")
        self.tool_calls = 0

    def schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def execute(
        self,
        name: str,
        args: dict[str, Any],
        ctx: Any,
        *,
        user_input: str,
        step_index: int = 0,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute a tool with whitelist/schema checks, timeout, retry and logging.

        Returns (result, meta).  Errors are returned as {"error": ..., "error_code": ...}
        so the LLM can recover; they are also logged with success=false.
        """
        self.tool_calls += 1
        args = args if isinstance(args, dict) else {}
        t0 = time.time()
        last_err: Exception | None = None
        last_trace = None
        for attempt in range(1, self.max_retries + 2):
            try:
                validate_args(name, args)
                handler = self.handlers.get(name)
                if handler is None:
                    raise ValidationError(f"工具 {name} 未注册", code="tool_not_whitelisted")
                with futures.ThreadPoolExecutor(max_workers=1) as ex:
                    fut = ex.submit(handler, args, ctx)
                    try:
                        raw = fut.result(timeout=self.timeout)
                    except futures.TimeoutError:
                        raise ToolError(f"工具 {name} 执行超时（>{self.timeout:.0f}s）", code="tool_timeout", retryable=True)
                sanitized, inj_flags = sanitize_tool_result(raw)
                result = sanitized if isinstance(sanitized, dict) else {"result": sanitized}
                if inj_flags:
                    result.setdefault("_guardrail_flags", inj_flags)
                latency = (time.time() - t0) * 1000
                model_version = result.get("model_version") if name == "predict_state" else None
                weather_source = result.get("source") if name == "get_weather" else None
                target_date = None
                for k in ("target_date", "date"):
                    if isinstance(result.get(k), str):
                        target_date = result[k]
                        break
                self.logger.log_tool_call(
                    session_id=getattr(ctx, "session_id", "unknown"),
                    user_input=user_input,
                    tool_name=name,
                    arguments=args,
                    output=result,
                    success=True,
                    latency_ms=latency,
                    error=None,
                    step_index=step_index,
                    model_version=model_version,
                    prompt_version=self.prompt_version,
                    weather_source=weather_source,
                    attempt=attempt,
                    user_id=getattr(ctx, "user_id", None),
                    target_date=target_date,
                )
                return result, {"success": True, "attempts": attempt, "latency_ms": round(latency, 1)}
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                retryable = isinstance(exc, ToolError) and exc.retryable
                # Validation and whitelist errors are never retried.
                if isinstance(exc, ValidationError):
                    retryable = False
                if not retryable or attempt >= self.max_retries + 1:
                    break
                # Log the failed attempt before retrying so logs prove the retry.
                self.logger.log_tool_call(
                    session_id=getattr(ctx, "session_id", "unknown"),
                    user_input=user_input,
                    tool_name=name,
                    arguments=args,
                    output={"error": getattr(exc, "message", str(exc))},
                    success=False,
                    latency_ms=(time.time() - t0) * 1000,
                    error=getattr(exc, "message", str(exc)),
                    step_index=step_index,
                    prompt_version=self.prompt_version,
                    attempt=attempt,
                    user_id=getattr(ctx, "user_id", None),
                )
                time.sleep(0.15 * attempt)
        latency = (time.time() - t0) * 1000
        err_msg = getattr(last_err, "message", str(last_err))
        err_code = getattr(last_err, "code", "tool_error")
        self.logger.log_tool_call(
            session_id=getattr(ctx, "session_id", "unknown"),
            user_input=user_input,
            tool_name=name,
            arguments=args,
            output={"error": err_msg},
            success=False,
            latency_ms=latency,
            error=err_msg,
            step_index=step_index,
            prompt_version=self.prompt_version,
            attempt=attempt,
            user_id=getattr(ctx, "user_id", None),
        )
        result = {"error": err_msg, "error_code": err_code, "tool": name}
        return result, {"success": False, "attempts": attempt, "latency_ms": round(latency, 1), "error": err_msg}
