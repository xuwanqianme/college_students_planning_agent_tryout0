"""Deterministic task estimation and day planning.

The LLM never computes durations or schedule arithmetic; it only supplies
tasks/constraints and explains the deterministic output.
"""
from __future__ import annotations

from typing import Any

TASK_TEMPLATES: dict[str, dict[str, Any]] = {
    "study": {"label": "学习/复习", "minutes": 45, "energy_demand": "high", "priority": "medium"},
    "assignment": {"label": "作业/报告", "minutes": 60, "energy_demand": "high", "priority": "high"},
    "reading": {"label": "阅读", "minutes": 40, "energy_demand": "medium", "priority": "medium"},
    "class": {"label": "上课", "minutes": 90, "energy_demand": "medium", "priority": "high"},
    "meeting": {"label": "会议/组会", "minutes": 60, "energy_demand": "medium", "priority": "high"},
    "exercise": {"label": "运动", "minutes": 45, "energy_demand": "high", "priority": "medium"},
    "social": {"label": "社交", "minutes": 90, "energy_demand": "medium", "priority": "low"},
    "rest": {"label": "休息", "minutes": 20, "energy_demand": "low", "priority": "low"},
    "meal": {"label": "吃饭", "minutes": 30, "energy_demand": "low", "priority": "medium"},
    "commute": {"label": "通勤", "minutes": 20, "energy_demand": "low", "priority": "medium"},
    "sleep_prep": {"label": "睡前准备", "minutes": 20, "energy_demand": "low", "priority": "medium"},
    "other": {"label": "其他", "minutes": 30, "energy_demand": "medium", "priority": "medium"},
}

CATEGORY_KEYWORDS: list[tuple[str, list[str]]] = [
    ("assignment", ["作业", "报告", "论文", "大作业", "课程设计", "实验报告", "deadline", "截止"]),
    ("study", ["复习", "学习", "预习", "背单词", "刷题", "编程", "写代码", "练习", "备考"]),
    ("reading", ["阅读", "读书", "看文献", "文献", "看书"]),
    ("class", ["上课", "课程", "讲座", "网课", "实验课"]),
    ("meeting", ["组会", "开会", "会议", "讨论", "面谈", "面试"]),
    ("exercise", ["跑步", "健身", "运动", "锻炼", "散步", "游泳", "骑行", "打球", "瑜伽"]),
    ("social", ["社交", "聚会", "约饭", "朋友", "社团", "活动"]),
    ("rest", ["休息", "放松", "午休", "冥想", "小憩"]),
    ("meal", ["吃饭", "午饭", "晚饭", "早餐", "午餐", "晚餐"]),
    ("commute", ["通勤", "坐车", "地铁", "公交", "骑车去"]),
    ("sleep_prep", ["睡前", "洗漱", "整理床", "准备睡觉"]),
]

PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}
DEMAND_RANK = {"high": 3, "medium": 2, "low": 1}
ENERGY_DEMAND_LABEL = {"high": "高", "medium": "中", "low": "低"}


def infer_category(text: str) -> str:
    s = (text or "").lower()
    for cat, kws in CATEGORY_KEYWORDS:
        if any(k.lower() in s for k in kws):
            return cat
    return "other"


def infer_priority(text: str) -> str:
    s = text or ""
    if any(k in s for k in ["必须", "截止", "ddl", "DDL", "优先", "重要", "紧急", "一定要"]):
        return "high"
    if any(k in s for k in ["可选", "有空", "顺便", "不着急", "随意"]):
        return "low"
    return "medium"


def _clamp_minutes(v: Any) -> tuple[int | None, str | None]:
    try:
        x = int(round(float(v)))
    except Exception:  # noqa: BLE001
        return None, "时长不是有效数字"
    if x < 5:
        return 5, "时长过短，已调整为5分钟"
    if x > 240:
        return 240, "单任务超过240分钟，已截断为240分钟"
    return x, None


def estimate_task(
    task: str,
    category: str | None = None,
    duration_minutes: Any = None,
    energy_demand: str | None = None,
    priority: str | None = None,
    llm_initial_minutes: Any = None,
    history_minutes: Any = None,
    source_text: str = "",
) -> dict[str, Any]:
    """Estimate a task's duration/load with explicit priority of sources.

    user value > history > template > LLM initial > 30 min fallback.
    """
    title = (task or "").strip()
    if not title:
        raise ValueError("task 不能为空")
    cat = (category or infer_category(title)).strip()
    if cat not in TASK_TEMPLATES:
        cat = "other"
    tpl = TASK_TEMPLATES[cat]
    notes: list[str] = []
    source = ""
    minutes: int | None = None

    if duration_minutes is not None:
        minutes, note = _clamp_minutes(duration_minutes)
        if minutes is not None:
            source = "user"
            if note:
                notes.append(note)
    if minutes is None and history_minutes is not None:
        minutes, note = _clamp_minutes(history_minutes)
        if minutes is not None:
            source = "history"
            if note:
                notes.append(note)
    if minutes is None:
        minutes = int(tpl["minutes"])
        source = "template"
        notes.append(f"使用活动模板（{tpl['label']}，{minutes}分钟）")
    if minutes is None and llm_initial_minutes is not None:
        minutes, _ = _clamp_minutes(llm_initial_minutes)
        source = "llm_initial"
    if minutes is None:
        minutes = 30
        source = "fallback"
    if energy_demand not in ENERGY_DEMAND_LABEL:
        energy_demand = tpl["energy_demand"]
    if priority not in PRIORITY_RANK:
        priority = infer_priority(title + " " + source_text)
        if priority == "medium":
            priority = tpl["priority"]

    return {
        "title": title,
        "category": cat,
        "category_label": tpl["label"],
        "duration_minutes": int(minutes),
        "energy_demand": energy_demand,
        "energy_demand_label": ENERGY_DEMAND_LABEL[energy_demand],
        "priority": priority,
        "source": source,
        "template_used": source == "template",
        "confidence": "high" if source in ("user", "history") else ("medium" if source == "template" else "low"),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------
def parse_hhmm(value: str, field: str = "time") -> int:
    if not isinstance(value, str) or ":" not in value:
        raise ValueError(f"{field} 必须是 HH:MM 格式")
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"{field} 必须是 HH:MM 格式")
    try:
        h, m = int(parts[0]), int(parts[1])
    except Exception:  # noqa: BLE001
        raise ValueError(f"{field} 必须是 HH:MM 格式")
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"{field} 超出范围")
    return h * 60 + m


def fmt_hhmm(minutes: int) -> str:
    minutes = int(round(minutes))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _intervals_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _subtract(base: list[tuple[int, int]], busy: list[tuple[int, int]]) -> list[tuple[int, int]]:
    free = _merge(base)
    for bs, be in _merge(busy):
        new = []
        for s, e in free:
            if be <= s or bs >= e:
                new.append((s, e))
            else:
                if s < bs:
                    new.append((s, bs))
                if be < e:
                    new.append((be, e))
        free = new
    return free


def _find_slot(free: list[tuple[int, int]], duration: int, earliest: int, latest: int) -> int | None:
    for s, e in free:
        start = max(s, earliest)
        if start + duration <= min(e, latest):
            return start
    return None


def plan_day(
    target_date: str,
    wake_time: str = "07:30",
    bedtime: str = "23:30",
    available_slots: list[dict[str, str]] | None = None,
    fixed_events: list[dict[str, Any]] | None = None,
    tasks: list[dict[str, Any]] | None = None,
    preferences: dict[str, Any] | None = None,
    predicted_state: dict[str, Any] | None = None,
    current_energy: str | None = None,
    sleep_minutes: Any = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically schedule tasks, fixed events, meals, breaks and wind-down."""
    cfg = {
        "break_minutes": 10,
        "wind_down_minutes": 30,
        "max_block_minutes": 90,
        "lunch_start": "12:00",
        "lunch_minutes": 30,
        "dinner_start": "18:00",
        "dinner_minutes": 30,
        "include_meals": True,
    }
    if config:
        cfg.update(config)
    prefs = preferences or {}
    break_minutes = int(prefs.get("break_minutes", cfg["break_minutes"]))
    include_meals = bool(prefs.get("include_meals", cfg["include_meals"]))
    wind_down_minutes = int(cfg["wind_down_minutes"])
    max_block = int(cfg["max_block_minutes"])
    warnings: list[str] = []
    conflicts: list[str] = []

    wake = parse_hhmm(wake_time, "wake_time")
    bed = parse_hhmm(bedtime, "bedtime")
    if bed <= wake:
        raise ValueError("bedtime 必须晚于 wake_time")
    day_start, day_end = wake, bed

    # ---- state ----
    state: dict[str, float] = {}
    state_source = "model"
    if predicted_state:
        for k in ["sleep_quality", "physical_energy", "cognitive_energy"]:
            try:
                state[k] = float(predicted_state[k])
            except Exception:  # noqa: BLE001
                state[k] = 3.0
    else:
        state = {"sleep_quality": 3.0, "physical_energy": 3.0, "cognitive_energy": 3.0}
        state_source = "neutral"
        warnings.append("未收到 predict_state 结果，排程按中性状态（3.0）处理，仅供参考。")
    if current_energy in ("low", "medium", "high"):
        val = {"low": 1.8, "medium": 3.0, "high": 4.2}[current_energy]
        state["cognitive_energy"] = val
        state["physical_energy"] = val
        state_source = "current_energy"
        warnings.append(f"排程按用户当前主观状态（{current_energy}）覆盖日级模型状态；模型原预测保留。")

    # ---- base window ----
    if available_slots:
        base = []
        for i, slot in enumerate(available_slots):
            s = parse_hhmm(slot.get("start", ""), f"available_slots[{i}].start")
            e = parse_hhmm(slot.get("end", ""), f"available_slots[{i}].end")
            if e <= s:
                raise ValueError(f"available_slots[{i}] 结束必须晚于开始")
            s2, e2 = max(s, day_start), min(e, day_end)
            if e2 > s2:
                base.append((s2, e2))
        if not base:
            warnings.append("可用时段与起床/就寝窗口没有交集，按起床到就寝窗口处理。")
            base = [(day_start, day_end)]
    else:
        base = [(day_start, day_end)]

    # ---- fixed events ----
    fixed_blocks: list[dict[str, Any]] = []
    for i, ev in enumerate(fixed_events or []):
        try:
            s = parse_hhmm(ev.get("start", ""), f"fixed_events[{i}].start")
            e = parse_hhmm(ev.get("end", ""), f"fixed_events[{i}].end")
        except ValueError as exc:
            raise ValueError(str(exc))
        if e <= s:
            raise ValueError(f"fixed_events[{i}] 结束必须晚于开始")
        title = str(ev.get("title", "固定事件")).strip() or "固定事件"
        if s < day_start or e > day_end:
            warnings.append(f"固定事件「{title}」超出起床/就寝窗口，已按原时间保留。")
        fixed_blocks.append(
            {
                "start": s,
                "end": e,
                "title": title,
                "type": "fixed",
                "energy_demand": ev.get("energy_demand", "medium") if ev.get("energy_demand") in ENERGY_DEMAND_LABEL else "medium",
                "priority": "high",
                "reason": "用户提供的固定安排",
            }
        )
    # conflict check among fixed events
    for i in range(len(fixed_blocks)):
        for j in range(i + 1, len(fixed_blocks)):
            if _intervals_overlap((fixed_blocks[i]["start"], fixed_blocks[i]["end"]), (fixed_blocks[j]["start"], fixed_blocks[j]["end"])):
                conflicts.append(f"固定事件「{fixed_blocks[i]['title']}」与「{fixed_blocks[j]['title']}」时间重叠。")

    # ---- meals / wind-down ----
    extra_blocks: list[dict[str, Any]] = []
    if include_meals:
        for label, start_s, mins in [
            ("午餐（建议）", cfg["lunch_start"], int(cfg["lunch_minutes"])),
            ("晚餐（建议）", cfg["dinner_start"], int(cfg["dinner_minutes"])),
        ]:
            try:
                ms = parse_hhmm(start_s)
            except ValueError:
                continue
            me = ms + mins
            if ms >= day_start and me <= day_end and not any(_intervals_overlap((ms, me), (b["start"], b["end"])) for b in fixed_blocks):
                extra_blocks.append(
                    {
                        "start": ms,
                        "end": me,
                        "title": label,
                        "type": "meal",
                        "energy_demand": "low",
                        "priority": "medium",
                        "reason": "建议用餐时间（可在偏好中关闭）",
                    }
                )
    if wind_down_minutes > 0 and bed - wind_down_minutes >= day_start:
        wd = (bed - wind_down_minutes, bed)
        if not any(_intervals_overlap(wd, (b["start"], b["end"])) for b in fixed_blocks + extra_blocks):
            extra_blocks.append(
                {
                    "start": wd[0],
                    "end": wd[1],
                    "title": "睡前准备",
                    "type": "wind_down",
                    "energy_demand": "low",
                    "priority": "medium",
                    "reason": "睡前30分钟不排高负荷任务",
                }
            )

    busy = [(b["start"], b["end"]) for b in fixed_blocks + extra_blocks]
    free = _subtract(base, busy)

    # ---- tasks ----
    task_list = []
    for i, t in enumerate(tasks or []):
        if not isinstance(t, dict):
            raise ValueError(f"tasks[{i}] 必须是对象")
        title = str(t.get("title", "")).strip()
        if not title:
            raise ValueError(f"tasks[{i}].title 不能为空")
        try:
            dur = int(round(float(t.get("duration_minutes", 0))))
        except Exception:  # noqa: BLE001
            raise ValueError(f"tasks[{i}].duration_minutes 必须是数字")
        if dur < 5 or dur > 480:
            raise ValueError(f"tasks[{i}].duration_minutes 需在 5–480 之间")
        demand = t.get("energy_demand", "medium")
        if demand not in ENERGY_DEMAND_LABEL:
            demand = "medium"
        priority = t.get("priority", "medium")
        if priority not in PRIORITY_RANK:
            priority = "medium"
        window = t.get("preferred_window", "any")
        if window not in ("morning", "afternoon", "evening", "any"):
            window = "any"
        task_list.append(
            {
                "title": title,
                "duration_minutes": dur,
                "energy_demand": demand,
                "priority": priority,
                "preferred_window": window,
                "category": t.get("category", "other"),
            }
        )
    # stable ordering: priority, then high demand, then preferred window, then title
    task_list.sort(
        key=lambda x: (
            PRIORITY_RANK[x["priority"]],
            -DEMAND_RANK[x["energy_demand"]],
            0 if x["preferred_window"] != "any" else 1,
            x["title"],
        )
    )

    schedule: list[dict[str, Any]] = [dict(b) for b in fixed_blocks + extra_blocks]
    unscheduled: list[dict[str, Any]] = []
    warnings_state: list[str] = []
    cognitive = state["cognitive_energy"]
    physical = state["physical_energy"]
    avg_state = (cognitive + physical) / 2.0

    def relevant_state(demand: str) -> float:
        # For high-demand tasks we use the weaker of the two capacities as a
        # conservative rule; low-demand tasks use the average.
        if demand == "high":
            return min(cognitive, physical)
        if demand == "low":
            return max(cognitive, physical)
        return avg_state

    def window_bounds(win: str) -> tuple[int, int]:
        if win == "morning":
            return day_start, min(day_end, 12 * 60)
        if win == "afternoon":
            return max(day_start, 12 * 60), min(day_end, 18 * 60)
        if win == "evening":
            return max(day_start, 18 * 60), day_end
        return day_start, day_end

    for t in task_list:
        rs = relevant_state(t["energy_demand"])
        if t["energy_demand"] == "high" and rs < 2.2 and t["priority"] != "high":
            unscheduled.append(
                {
                    "title": t["title"],
                    "duration_minutes": t["duration_minutes"],
                    "reason": f"当前状态偏低（相关精力 {rs:.1f}/5），且优先级不是最高；建议改期或拆小。",
                }
            )
            continue

        # Split long tasks into blocks (keeps the scheduler readable and adds breaks).
        blocks: list[int] = []
        if t["duration_minutes"] > max_block:
            n = (t["duration_minutes"] + max_block - 1) // max_block
            base_min = t["duration_minutes"] // n
            rem = t["duration_minutes"] - base_min * n
            blocks = [base_min + (1 if i < rem else 0) for i in range(n)]
        else:
            blocks = [t["duration_minutes"]]

        placed: list[dict[str, Any]] = []
        ok = True
        current_free = free
        for bi, bdur in enumerate(blocks):
            win_s, win_e = window_bounds(t["preferred_window"])
            start = _find_slot(current_free, bdur, win_s, win_e)
            used_fallback = False
            if start is None and t["preferred_window"] != "any":
                start = _find_slot(current_free, bdur, day_start, day_end)
                used_fallback = start is not None
            if start is None:
                ok = False
                break
            end = start + bdur
            label = t["title"] if len(blocks) == 1 else f"{t['title']}（{bi + 1}/{len(blocks)}）"
            reason_bits = [f"优先级{ {'high': '高', 'medium': '中', 'low': '低'}[t['priority']] }"]
            reason_bits.append(f"负荷{ENERGY_DEMAND_LABEL[t['energy_demand']]}")
            if t["energy_demand"] == "high" and rs < 2.8:
                reason_bits.append("状态偏低，已加长休息并建议缩短/改期")
            placed.append(
                {
                    "start": start,
                    "end": end,
                    "title": label,
                    "type": "task",
                    "duration_minutes": bdur,
                    "energy_demand": t["energy_demand"],
                    "priority": t["priority"],
                    "category": t["category"],
                    "reason": "；".join(reason_bits),
                    "warning": "状态与高负荷任务不完全匹配，建议关注体感。" if (t["energy_demand"] == "high" and rs < 2.8) else None,
                }
            )
            # reserve task + break (keep the break reserved consistently with commit)
            add_break = break_minutes if bdur >= 30 else 0
            if t["energy_demand"] == "high" and rs < 2.8:
                add_break = max(add_break, 15)
            new_busy = [(start, end)]
            if add_break:
                b_end = min(end + add_break, day_end)
                if b_end > end:
                    new_busy.append((end, b_end))
            current_free = _subtract(current_free, new_busy)
            if used_fallback:
                warnings.append(f"任务「{t['title']}」在偏好时段无空位，已改排到其他可用时段。")
        if not ok:
            unscheduled.append(
                {
                    "title": t["title"],
                    "duration_minutes": t["duration_minutes"],
                    "reason": "剩余可用时间不足（或固定事件/用餐/睡前准备占用过多），未能排入。",
                }
            )
            continue
        # commit placed blocks + breaks to schedule
        for p in placed:
            schedule.append(p)
            busy.append((p["start"], p["end"]))
            add_break = break_minutes if p["duration_minutes"] >= 30 else 0
            if p["energy_demand"] == "high" and rs < 2.8:
                add_break = max(add_break, 15)
            if add_break:
                b_end = min(p["end"] + add_break, day_end)
                if b_end > p["end"]:
                    # don't add a break if it would overlap an existing fixed block
                    if not any(_intervals_overlap((p["end"], b_end), (b["start"], b["end"])) for b in fixed_blocks + extra_blocks + [x for x in schedule if x["type"] == "task"]):
                        schedule.append(
                            {
                                "start": p["end"],
                                "end": b_end,
                                "title": "休息/缓冲",
                                "type": "break",
                                "energy_demand": "low",
                                "priority": "low",
                                "reason": "连续任务之间的缓冲",
                            }
                        )
                        busy.append((p["end"], b_end))
        free = current_free
        if t["energy_demand"] == "high" and rs < 2.8:
            warnings_state.append(f"高负荷任务「{t['title']}」与当前状态（{rs:.1f}/5）不完全匹配，建议缩短、拆小或改期。")

    schedule.sort(key=lambda x: (x["start"], x["end"]))
    # remove trailing breaks that are not followed by any task/event
    cleaned: list[dict[str, Any]] = []
    for i, b in enumerate(schedule):
        if b["type"] == "break":
            later = schedule[i + 1 :]
            if not any(x["type"] in ("task", "fixed", "meal", "wind_down") for x in later):
                continue
        cleaned.append(b)
    schedule = cleaned

    # free minutes after all scheduled blocks
    all_busy = [(b["start"], b["end"]) for b in schedule]
    remaining = _subtract(base, all_busy)
    free_minutes = sum(e - s for s, e in remaining)
    scheduled_task_minutes = sum(b["duration_minutes"] for b in schedule if b["type"] == "task")

    warnings.extend(warnings_state)
    if unscheduled:
        warnings.append(f"有 {len(unscheduled)} 项任务未能排入，请查看 unscheduled 与 alternatives。")

    alternatives: list[str] = []
    if unscheduled:
        for u in unscheduled[:3]:
            alternatives.append(f"将「{u['title']}」缩短或拆成两段，或改到明天/周末。")
        alternatives.append("优先保留高优先级任务，低优先级任务顺延。")
    if avg_state < 2.6:
        alternatives.append("今天状态偏低：减少高负荷任务，增加20–30分钟休息，必要时只完成最高优先级的一件事。")
    if not alternatives:
        alternatives.append("保留20分钟机动时间；若临时有事，优先顺延低优先级任务。")
    if current_energy:
        alternatives.append("如果主观感受与模型预测差异很大，可以告诉我，我会按你的当前状态重排（不覆盖原预测）。")

    # Convert internal minute integers to HH:MM for display/contract.
    display_schedule = []
    for b in schedule:
        item = dict(b)
        item["start_min"] = int(b["start"])
        item["end_min"] = int(b["end"])
        item["start"] = fmt_hhmm(b["start"])
        item["end"] = fmt_hhmm(b["end"])
        display_schedule.append(item)

    return {
        "target_date": target_date,
        "wake_time": fmt_hhmm(wake),
        "bedtime": fmt_hhmm(bed),
        "state_used": {
            "sleep_quality": round(state["sleep_quality"], 2),
            "physical_energy": round(state["physical_energy"], 2),
            "cognitive_energy": round(state["cognitive_energy"], 2),
            "source": state_source,
            "current_energy": current_energy,
        },
        "schedule": display_schedule,
        "unscheduled": unscheduled,
        "warnings": warnings,
        "conflicts": conflicts,
        "alternatives": alternatives,
        "totals": {
            "window_minutes": day_end - day_start,
            "scheduled_task_minutes": int(scheduled_task_minutes),
            "free_minutes": int(free_minutes),
            "unscheduled_count": len(unscheduled),
        },
        "assumptions": [
            "预测时点为09:00，状态为日级估计，不预测逐小时精力曲线。",
            "排程由确定性程序计算；LLM只负责理解、调用工具与解释。",
            "高负荷任务与当前状态不匹配时，程序会给出警告而不是偷偷改分。",
        ],
        "source": "deterministic_planner_v1",
    }
