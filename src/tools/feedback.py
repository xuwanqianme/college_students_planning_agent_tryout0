"""save_feedback tool: store user corrections without overwriting predictions."""
from __future__ import annotations

from typing import Any

from .context import ToolContext
from .errors import ToolError, ValidationError

ALLOWED_KEYS = {
    "corrected_sleep_quality",
    "corrected_physical_energy",
    "corrected_cognitive_energy",
    "sleep_quality",
    "physical_energy",
    "cognitive_energy",
    "sleep_minutes",
    "sleep_last_night_minutes",
    "current_energy",
    "note",
}


def save_feedback(args: dict[str, Any], ctx: ToolContext, store: Any) -> dict[str, Any]:
    prediction_id = str(args.get("prediction_id") or "").strip()
    if not prediction_id:
        raise ValidationError("prediction_id 必填")
    prediction = store.get_prediction(prediction_id)
    if prediction is None:
        raise ToolError(f"未找到预测 {prediction_id}，无法保存反馈。", code="prediction_not_found")
    if prediction.get("user_id") != ctx.user_id:
        raise ValidationError("只能对当前授权用户的预测保存反馈。", code="unauthorized_user")
    fb = args.get("feedback")
    if not isinstance(fb, dict) or not fb:
        raise ValidationError("feedback 必须是非空对象")
    unknown = sorted(set(fb.keys()) - ALLOWED_KEYS)
    if unknown:
        raise ValidationError("feedback 包含不支持的字段：" + "、".join(unknown))
    clean: dict[str, Any] = {}
    for key in ("corrected_sleep_quality", "corrected_physical_energy", "corrected_cognitive_energy"):
        if key in fb:
            try:
                v = float(fb[key])
            except Exception:  # noqa: BLE001
                raise ValidationError(f"{key} 必须是 1–5 的数字")
            if not (1.0 <= v <= 5.0):
                raise ValidationError(f"{key} 需在 1–5 之间")
            clean[key] = round(v, 2)
    for key in ("sleep_minutes", "sleep_last_night_minutes"):
        if key in fb:
            try:
                v = float(fb[key])
            except Exception:  # noqa: BLE001
                raise ValidationError(f"{key} 必须是 0–900 的数字（分钟）")
            if not (0.0 <= v <= 900.0):
                raise ValidationError(f"{key} 需在 0–900 分钟之间")
            clean["sleep_minutes"] = round(v, 1)
    if "current_energy" in fb:
        if fb["current_energy"] not in ("low", "medium", "high"):
            raise ValidationError("current_energy 必须是 low/medium/high")
        clean["current_energy"] = fb["current_energy"]
    if "note" in fb:
        note = str(fb["note"]).strip()[:500]
        clean["note"] = note
    if not clean:
        raise ValidationError("feedback 中没有可保存的有效字段")

    source = str(args.get("source") or "user")[:40]
    timestamp = str(args.get("timestamp") or "")
    clean["_timestamp"] = timestamp
    feedback_id = store.save_feedback(prediction_id, ctx.user_id, clean, source=source)
    ctx.memory.setdefault("feedback", []).append({"prediction_id": prediction_id, "feedback_id": feedback_id, **clean})
    if clean.get("current_energy"):
        ctx.current_energy = clean["current_energy"]
    if clean.get("sleep_minutes") is not None:
        ctx.sleep_minutes = float(clean["sleep_minutes"])
    ctx.tool_outputs["save_feedback"] = {"feedback_id": feedback_id, "prediction_id": prediction_id}
    return {
        "feedback_id": feedback_id,
        "prediction_id": prediction_id,
        "stored_fields": sorted(k for k in clean if not k.startswith("_")),
        "source": source,
        "original_prediction_preserved": True,
        "note": "反馈已留痕；原预测未被覆盖。当前会话与后续规划可参考用户反馈，并标注来源。",
    }
