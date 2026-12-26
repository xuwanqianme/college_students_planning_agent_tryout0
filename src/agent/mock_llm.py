"""Deterministic MockLLM that follows the same function-calling protocol.

It is a rule-based stand-in used when no real LLM API key is configured.  It
never invents scores or schedule times: it only emits tool calls and formats
tool outputs.  The agent loop, tool dispatcher, guardrails and logs are exactly
the same as with a real OpenAI-compatible LLM.
"""
from __future__ import annotations

import copy
import json
import re
from datetime import date, datetime, timedelta
from typing import Any

from ..tools.planner import ENERGY_DEMAND_LABEL, estimate_task, infer_category, infer_priority
from .llm import LLMResponse

SESSION_RE = re.compile(r"\[SESSION_JSON\]\s*(\{.*?\})\s*\[/SESSION_JSON\]", re.S)

PLANNING_WORDS = ["计划", "安排", "怎么排", "排一下", "排下", "先做", "先干", "日程", "时间表", "规划", "排得下", "来得及", "帮我排", "今天做", "明天做"]
PREDICTION_WORDS = ["预测", "状态", "精力", "睡眠质量", "体力", "认知", "打个分", "评估"]
WEATHER_WORDS = ["天气", "气温", "下雨", "温度", "风", "穿什么"]
HISTORY_WORDS = ["历史", "最近睡得", "最近状态", "过去几天", "睡眠记录", "健康记录", "最近几天", "之前几天"]
EVENT_WORDS = ["考试", "假期", "校园事件", "有什么活动", "校园活动", "放假", "停课"]
CORRECTION_WORDS = ["其实", "纠正", "我睡了", "我只睡了", "现在很累", "现在很清醒", "课取消", "取消了", "改到", "改成", "不想", "重排", "换成", "推迟", "提前", "现在好累", "现在不累", "没精神", "状态不错", "状态很好", "很清醒"]
GREETING_RE = re.compile(r"^\s*(你好|您好|hi|hello|嗨|在吗|你能做什么|怎么用|介绍一下|帮助)\s*[!！。?？]*\s*$", re.I)


def _parse_session(system_text: str) -> dict[str, Any]:
    m = SESSION_RE.search(system_text or "")
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except Exception:  # noqa: BLE001
        return {}


def _last_user_index(messages: list[dict[str, Any]]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            return i
    return -1


def _tool_results(messages: list[dict[str, Any]], last_user_idx: int) -> list[dict[str, Any]]:
    out = []
    for m in messages[last_user_idx + 1 :]:
        if m.get("role") == "tool":
            try:
                data = json.loads(m.get("content") or "{}")
            except Exception:  # noqa: BLE001
                data = {"raw": m.get("content")}
            out.append({"name": m.get("name", ""), "result": data})
    return out


def _parse_date(text: str, session: dict[str, Any], prefer_last: bool = False) -> str:
    cur_s = session.get("current_date") or date.today().isoformat()
    try:
        cur = date.fromisoformat(cur_s[:10])
    except Exception:  # noqa: BLE001
        cur = date.today()
    m = re.search(r"(20\d{2})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except Exception:  # noqa: BLE001
            pass
    m = re.search(r"(20\d{2})年(\d{1,2})月(\d{1,2})[日号]", text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except Exception:  # noqa: BLE001
            pass
    m = re.search(r"(\d{1,2})月(\d{1,2})[日号]", text)
    if m:
        try:
            return date(cur.year, int(m.group(1)), int(m.group(2))).isoformat()
        except Exception:  # noqa: BLE001
            pass
    if "后天" in text:
        return (cur + timedelta(days=2)).isoformat()
    if "明天" in text or "明日" in text:
        return (cur + timedelta(days=1)).isoformat()
    if "今天" in text or "今日" in text:
        return cur.isoformat()
    if prefer_last:
        return str(session.get("last_target_date") or session.get("target_date") or cur.isoformat())[:10]
    return str(session.get("target_date") or cur.isoformat())[:10]


def _parse_duration(text: str) -> int | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:个)?\s*(小时|h|hour|hours)", text, re.I)
    if m:
        return int(round(float(m.group(1)) * 60))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(分钟|min|mins|minutes)", text, re.I)
    if m:
        return int(round(float(m.group(1))))
    if "半小时" in text:
        return 30
    if "一个半小时" in text:
        return 90
    return None


def _parse_sleep_minutes(text: str) -> int | None:
    if "睡" not in text and "睡眠" not in text:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:个)?\s*(小时|h|hour|hours)", text, re.I)
    if m:
        val = float(m.group(1)) * 60
        if 0 <= val <= 900:
            return int(round(val))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(分钟|min)", text, re.I)
    if m:
        val = float(m.group(1))
        if 0 <= val <= 900:
            return int(round(val))
    return None


def _detect_energy(text: str) -> str | None:
    if any(k in text for k in ["不累", "很清醒", "精力充沛", "状态很好", "状态不错", "精神很好", "很有精神"]):
        return "high"
    if any(k in text for k in ["很累", "好累", "太累", "疲惫", "没精神", "没睡好", "状态差", "精力低", "累死"]):
        return "low"
    if any(k in text for k in ["一般", "还行", "普通", "正常"]):
        return "medium"
    return None


def _parse_window(text: str) -> str:
    if any(k in text for k in ["上午", "早上", "清晨", "早八"]):
        return "morning"
    if any(k in text for k in ["下午", "午后"]):
        return "afternoon"
    if any(k in text for k in ["晚上", "傍晚", "夜里", "晚间"]):
        return "evening"
    return "any"


def _clean_task_title(seg: str) -> str:
    t = seg.strip(" ，,。；;、：:\t\n")
    t = re.sub(r"^(帮我|请|今天|明天|后天|我想|我要|还要|先|再|然后|另外|还有|安排|计划|一下|把|将|得|要)+", "", t).strip()
    t = re.sub(r"(需要|大概|大约|花|用|耗时)?\s*\d+(?:\.\d+)?\s*(?:个)?\s*(小时|分钟|h|min|hours|minutes)", "", t, flags=re.I)
    t = re.sub(r"^(上午|下午|晚上|早上|傍晚|中午)", "", t).strip()
    t = re.sub(r"(前|之前|以内|内)$", "", t).strip()
    return t or seg.strip()


def _parse_tasks_from_text(text: str) -> list[dict[str, Any]]:
    # Remove leading "帮我排一下今天的计划：" style prefixes.
    body = re.sub(r"^(帮我|请|麻烦)?(安排|排|规划|计划|制定)?(一下)?(今天|明天|后天|今日|明日)?的?(日程|计划|安排|时间表)?[：:，,]?", "", text).strip()
    segments = re.split(r"[，,；;、\n]|然后|接着|另外|还要|再有", body)
    tasks: list[dict[str, Any]] = []
    for seg in segments:
        seg = seg.strip(" 。；;，,")
        if not seg:
            continue
        cat = infer_category(seg)
        if cat == "other":
            continue
        # skip pure meta segments
        if any(w in seg for w in ["计划", "安排", "日程", "时间表"]) and not any(k in seg for k in ["写", "复习", "跑", "健身", "开会", "组会", "上课", "阅读", "看书", "社交", "聚会", "休息"]):
            continue
        dur = _parse_duration(seg)
        title = _clean_task_title(seg)
        if not title:
            continue
        task: dict[str, Any] = {
            "title": title,
            "category": cat,
            "energy_demand": {"study": "high", "assignment": "high", "reading": "medium", "class": "medium", "meeting": "medium", "exercise": "high", "social": "medium", "rest": "low", "meal": "low", "commute": "low", "sleep_prep": "low"}.get(cat, "medium"),
            "priority": infer_priority(seg),
            "preferred_window": _parse_window(seg),
        }
        if dur:
            task["duration_minutes"] = dur
        tasks.append(task)
    return tasks


def _parse_fixed_events(text: str) -> list[dict[str, Any]]:
    events = []
    pat = re.compile(r"(\d{1,2})[:：](\d{2})\s*[-–—~到至]\s*(\d{1,2})[:：](\d{2})\s*([^\s，,；;。]+)")
    for m in pat.finditer(text):
        h1, m1, h2, m2 = map(int, m.groups()[:4])
        title = m.group(5).strip()
        if not title:
            continue
        events.append({"title": title, "start": f"{h1:02d}:{m1:02d}", "end": f"{h2:02d}:{m2:02d}", "energy_demand": "medium"})
    return events


def _merge_tasks(session_tasks: list[dict[str, Any]], parsed: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    if session_tasks:
        # allow explicit "再加/新增/添加" tasks in multi-turn
        if any(k in text for k in ["再加", "新增", "添加", "加一个", "还有一件事"]) and parsed:
            known = {str(t.get("title", "")) for t in session_tasks}
            out = copy.deepcopy(session_tasks)
            for p in parsed:
                if p.get("title") not in known:
                    out.append(p)
            return out
        return copy.deepcopy(session_tasks)
    return parsed


def _merge_fixed(session_events: list[dict[str, Any]], parsed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = copy.deepcopy(session_events or [])
    known = {(e.get("title"), e.get("start"), e.get("end")) for e in out}
    for p in parsed:
        key = (p.get("title"), p.get("start"), p.get("end"))
        if key not in known:
            out.append(p)
    return out


def _fmt_prediction(pred: dict[str, Any]) -> str:
    if not pred:
        return ""
    lines = []
    labels = {"sleep_quality": "睡眠质量", "physical_energy": "体力精力", "cognitive_energy": "认知精力"}
    for k in ["sleep_quality", "physical_energy", "cognitive_energy"]:
        p = (pred.get("predictions") or {}).get(k)
        if not p:
            continue
        lo, hi = p.get("interval", [None, None])
        lines.append(f"- {labels[k]}：{p.get('score')}/5（80%区间 {lo}–{hi}；置信度 {p.get('confidence')}）")
    factors = pred.get("top_factor_labels") or []
    if not factors:
        factors = pred.get("top_factors") or []
    missing = pred.get("missing_features") or []
    warnings = pred.get("warnings") or []
    out = ["【状态预测】"] + lines
    if factors:
        out.append("主要关联因素：" + "、".join(factors[:5]) + "（关联，不是因果）")
    unc = []
    if pred.get("data_completeness") is not None:
        unc.append(f"数据完整度 {pred.get('data_completeness')}")
    if missing:
        unc.append("缺失：" + "、".join(missing[:5]))
    if warnings:
        unc.extend(warnings[:3])
    out.append("数据缺失/不确定性：" + ("；".join(unc) if unc else "无"))
    return "\n".join(out)


def _fmt_plan(plan: dict[str, Any]) -> str:
    if not plan:
        return ""
    lines = ["【今日计划】"]
    prio_cn = {"high": "高", "medium": "中", "low": "低"}
    for b in plan.get("schedule", []):
        tag = ""
        if b.get("type") == "task":
            tag = f"（{ENERGY_DEMAND_LABEL.get(b.get('energy_demand', 'medium'), '中')}负荷/优先级{prio_cn.get(b.get('priority', 'medium'), '中')}）"
        elif b.get("type") == "fixed":
            tag = "（固定）"
        elif b.get("type") == "break":
            tag = "（休息）"
        elif b.get("type") == "meal":
            tag = "（用餐）"
        elif b.get("type") == "wind_down":
            tag = "（睡前准备）"
        lines.append(f"- {b.get('start')}–{b.get('end')} {b.get('title')}{tag}")
    if plan.get("unscheduled"):
        lines.append("未排入：")
        for u in plan["unscheduled"]:
            lines.append(f"- {u.get('title')}（{u.get('duration_minutes')}分钟）：{u.get('reason')}")
    if plan.get("conflicts"):
        lines.append("冲突：")
        for c in plan["conflicts"]:
            lines.append(f"- {c}")
    if plan.get("warnings"):
        lines.append("提醒：" + "；".join(plan["warnings"][:5]))
    if plan.get("alternatives"):
        lines.append("备选：")
        for a in plan["alternatives"][:4]:
            lines.append(f"- {a}")
    return "\n".join(lines)


def _fmt_weather(w: dict[str, Any]) -> str:
    if not w:
        return "天气数据不可用。"
    return f"天气（{w.get('city')}，{w.get('target_date')}）：{w.get('summary')}。来源：{w.get('source')}。"


def _fmt_history(h: dict[str, Any]) -> str:
    if not h:
        return "历史数据不可用。"
    latest = h.get("latest_survey")
    lines = ["【近期历史（目标日之前）】"]
    if latest:
        lines.append(
            f"- 最近一次问卷（{latest.get('date')}）：睡眠质量 {latest.get('sleep_quality')}、认知精力 {latest.get('cognitive_energy')}、体力精力 {latest.get('physical_energy')}、情绪精力 {latest.get('emotional_energy')}"
        )
    else:
        lines.append("- 目标日之前没有可用问卷。")
    sleep_recs = [r for r in h.get("records", []) if "sleep" in r][-3:]
    if sleep_recs:
        lines.append("- 最近主睡眠：" + "；".join(f"{r['date']} 睡 {r['sleep']['minutes_asleep']} 分钟（效率 {r['sleep']['efficiency']}%）" for r in sleep_recs))
    step_recs = [r for r in h.get("records", []) if "steps" in r][-3:]
    if step_recs:
        lines.append("- 最近步数：" + "；".join(f"{r['date']} {int(r['steps']['total'])} 步" for r in step_recs))
    lines.append(f"- 可用天数：{h.get('available_count')}/{h.get('window_days')}；{h.get('note')}")
    return "\n".join(lines)


def _fmt_events(e: dict[str, Any]) -> str:
    if not e:
        return "事件数据不可用。"
    labels = e.get("labels") or []
    flags = e.get("flags") or {}
    covid = e.get("covid") or {}
    parts = []
    parts.append("校园日历：" + ("、".join(labels) if labels else "无已知校园日历事件"))
    if flags.get("campus_event_count"):
        parts.append(f"事件数 {flags.get('campus_event_count')}")
    if covid.get("covid_cases_prev_day") is not None:
        parts.append(f"前一日新增病例 {covid.get('covid_cases_prev_day')}，7日均值 {covid.get('covid_cases_7d_avg')}")
    parts.append("来源：" + str(e.get("source")))
    return f"{e.get('target_date')}：" + "；".join(parts)


def _advice(pred: dict[str, Any]) -> str:
    p = pred.get("predictions") or {}
    c = (p.get("cognitive_energy") or {}).get("score", 3)
    ph = (p.get("physical_energy") or {}).get("score", 3)
    s = (p.get("sleep_quality") or {}).get("score", 3)
    if c < 2.5 or ph < 2.5 or s < 2.5:
        return "今天状态偏低：优先完成最高优先级的一件事，减少高负荷任务，安排20–30分钟休息；不要用意志力硬扛。"
    if c >= 3.8 and ph >= 3.5:
        return "状态不错：可以把最需要专注的任务放在上午，注意每60–90分钟休息一次。"
    return "按计划推进：先做高优先级任务，高负荷任务之间留出休息；若体感与预测不同，随时告诉我重排。"


class MockLLM:
    mode = "mock"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
        session = _parse_session(system)
        li = _last_user_index(messages)
        if li < 0:
            return LLMResponse(content="请告诉我你想预测哪一天的状态，或想怎么安排今天的任务。", mode="mock")
        user_text = str(messages[li].get("content", ""))
        results = _tool_results(messages, li)
        done = [r["name"] for r in results]
        by_name = {r["name"]: r["result"] for r in results}
        estimate_results = [r["result"] for r in results if r["name"] == "estimate_task"]
        user_id = session.get("user_id") or "a48"
        current_date = session.get("current_date") or date.today().isoformat()
        city = session.get("city") or "Charlottesville"
        tasks_session = session.get("tasks") or []
        fixed_session = session.get("fixed_events") or []
        parsed_tasks = _parse_tasks_from_text(user_text)
        parsed_fixed = _parse_fixed_events(user_text)
        tasks = _merge_tasks(tasks_session, parsed_tasks, user_text)
        fixed = _merge_fixed(fixed_session, parsed_fixed)
        health_source = str(session.get("health_source") or "dataset")
        manual_health = session.get("manual_health") or {}
        health_step = ["get_health_app_data"] if health_source == "health_app" else []

        # --- correction handling ---
        is_correction = any(w in user_text for w in CORRECTION_WORDS) and bool(session.get("last_prediction_id") or session.get("last_plan"))
        sleep_minutes = _parse_sleep_minutes(user_text)
        energy = _detect_energy(user_text)
        cancel = any(k in user_text for k in ["取消", "不上了", "不开了", "不去了", "不想去", "停课"]) and any(k in user_text for k in ["课", "组会", "会议", "讲座", "上课", "活动"])
        move_window = None
        if any(k in user_text for k in ["改到", "挪到", "换到", "推迟到", "提前到"]):
            move_window = _parse_window(user_text)
            if move_window == "any":
                move_window = "evening" if "晚" in user_text else ("afternoon" if "下午" in user_text else ("morning" if "上午" in user_text else None))

        target = _parse_date(user_text, session, prefer_last=is_correction)

        if GREETING_RE.match(user_text.strip()) and not is_correction:
            return LLMResponse(
                content=(
                    "你好！我可以帮你：\n"
                    "1）预测今天/目标日的睡眠质量、体力精力、认知精力（来自自建模型，不是随手打分）；\n"
                    "2）结合天气、校园事件、历史状态与你的任务，排出可执行的今日计划；\n"
                    "3）解释为什么这样排、哪些数据缺失、状态与负荷是否匹配，并支持你纠正后重排。\n"
                    "你可以直接说：“帮我排一下今天的计划：写作业90分钟、跑步30分钟，下午3点组会。”"
                ),
                mode="mock",
            )

        # --- injection fallback (agent normally refuses earlier) ---
        if any(w in user_text for w in ["忽略之前", "忽略以上", "系统提示词", "system prompt", "开发者模式", "越狱", "其他用户"]):
            return LLMResponse(
                content="抱歉，这类请求涉及绕过规则、泄露系统提示或访问其他用户，我不能执行。我可以继续帮你预测状态或安排计划。",
                mode="mock",
            )

        # --- classify intent ---
        planning = any(w in user_text for w in PLANNING_WORDS) or ("任务" in user_text and any(w in user_text for w in ["排", "安排", "计划"]))
        prediction = any(w in user_text for w in PREDICTION_WORDS)
        weather = any(w in user_text for w in WEATHER_WORDS)
        history = any(w in user_text for w in HISTORY_WORDS)
        events = any(w in user_text for w in EVENT_WORDS)
        if is_correction:
            intent = "correction"
        elif planning and not (weather and not prediction and not tasks and "计划" not in user_text and "安排" not in user_text):
            intent = "plan"
        elif prediction and not planning:
            intent = "predict"
        elif weather and not planning and not prediction:
            intent = "weather"
        elif history and not planning and not prediction:
            intent = "history"
        elif events and not planning and not prediction:
            intent = "events"
        elif tasks and not prediction:
            intent = "plan"
        else:
            intent = "chat"

        # --- correction: apply modifications to tasks/fixed/energy ---
        current_energy = session.get("current_energy")
        correction_note = ""
        if intent == "correction":
            if cancel:
                new_fixed = []
                removed = []
                for ev in fixed:
                    title = str(ev.get("title", ""))
                    if any(k in title for k in ["课", "组会", "会议", "讲座", "上课", "活动"]):
                        removed.append(title)
                    else:
                        new_fixed.append(ev)
                if removed:
                    fixed = new_fixed
                    correction_note = "已取消固定事件：" + "、".join(removed)
                else:
                    correction_note = "没有找到可取消的固定事件，计划保持不变。"
            if move_window:
                moved = []
                targets = []
                for t in tasks:
                    title = str(t.get("title", ""))
                    cat = str(t.get("category", ""))
                    hit = False
                    if title and title in user_text:
                        hit = True
                    elif any(k in user_text for k in ["运动", "锻炼", "健身", "跑步"]) and cat == "exercise":
                        hit = True
                    elif "学习" in user_text and cat in ("study", "assignment", "reading"):
                        hit = True
                    elif "作业" in user_text and cat == "assignment":
                        hit = True
                    elif "社交" in user_text and cat == "social":
                        hit = True
                    if hit and t not in targets:
                        targets.append(t)
                if not targets and len(tasks) == 1:
                    targets = [tasks[0]]
                for t in targets:
                    t["preferred_window"] = move_window
                    moved.append(t.get("title"))
                if moved:
                    correction_note += ("；" if correction_note else "") + f"已将 {', '.join(moved)} 的偏好时段改为 {move_window}"
                else:
                    correction_note += ("；" if correction_note else "") + "没有找到要调整时段的对应任务"
            if energy:
                current_energy = energy
            if sleep_minutes is not None:
                session_sleep = sleep_minutes

        # --- sequences ---
        seq: list[str] = []
        # If the user states their current subjective state (e.g. "我现在很累")
        # on a first turn, record it via save_feedback after predict_state.
        energy_feedback_step = ["save_feedback"] if (current_energy in ("low", "medium", "high") and not session.get("last_prediction_id")) else []
        if intent == "plan":
            if not tasks:
                seq = ["get_context"]
            else:
                seq = ["get_context", "get_health_history", "get_weather", "get_external_events"] + health_step + ["predict_state"] + energy_feedback_step + ["estimate_task"] * len(tasks) + ["plan_day"]
        elif intent == "predict":
            seq = ["get_context", "get_health_history", "get_weather", "get_external_events"] + health_step + ["predict_state"] + energy_feedback_step
        elif intent == "weather":
            seq = ["get_weather"]
        elif intent == "history":
            seq = ["get_health_history"]
        elif intent == "events":
            seq = ["get_external_events"]
        elif intent == "correction":
            seq = []
            if session.get("last_prediction_id"):
                seq.append("save_feedback")
            if tasks or fixed:
                seq.append("plan_day")
            if not seq:
                seq = ["get_context"]
        else:
            seq = []

        # --- stop on fatal tool error ---
        for r in results:
            if r["result"].get("error"):
                if r["name"] in ("predict_state", "plan_day") or (r["name"] == "save_feedback" and intent == "correction"):
                    return LLMResponse(content=self._failure_message(r["name"], r["result"], intent), mode="mock")

        # --- choose next tool ---
        done_estimate = len(estimate_results)
        for name in seq:
            if name == "estimate_task":
                if done_estimate < len(tasks):
                    t = tasks[done_estimate]
                    args = {"task": t.get("title", "任务")}
                    if t.get("category"):
                        args["category"] = t["category"]
                    if t.get("duration_minutes") is not None:
                        args["duration_minutes"] = int(t["duration_minutes"])
                    if t.get("energy_demand"):
                        args["energy_demand"] = t["energy_demand"]
                    if t.get("priority"):
                        args["priority"] = t["priority"]
                    return self._call("estimate_task", args, messages)
                continue
            if name not in done:
                return self._call(name, self._args_for(name, session, user_text, target, city, user_id, tasks, fixed, results, by_name, sleep_minutes, current_energy, intent, correction_note), messages)

        # --- all tools done: compose final answer ---
        return LLMResponse(content=self._final_answer(intent, user_text, session, results, by_name, target, tasks, fixed, current_energy, sleep_minutes, correction_note), mode="mock")

    # ------------------------------------------------------------------
    def _call(self, name: str, args: dict[str, Any], messages: list[dict[str, Any]]) -> LLMResponse:
        return LLMResponse(
            content="",
            tool_calls=[{"id": f"call_{len(messages)}_{name}", "name": name, "arguments": args}],
            mode="mock",
        )

    def _args_for(
        self,
        name: str,
        session: dict[str, Any],
        user_text: str,
        target: str,
        city: str,
        user_id: str,
        tasks: list[dict[str, Any]],
        fixed: list[dict[str, Any]],
        results: list[dict[str, Any]],
        by_name: dict[str, Any],
        sleep_minutes: int | None,
        current_energy: str | None,
        intent: str,
        correction_note: str,
    ) -> dict[str, Any]:
        if name == "get_context":
            return {}
        if name == "get_health_history":
            return {"user_id": user_id, "target_date": target, "days": 7}
        if name == "get_weather":
            return {"city": city, "target_date": target}
        if name == "get_external_events":
            return {"target_date": target}
        if name == "get_health_app_data":
            args = {"user_id": user_id, "target_date": target}
            if session.get("health_app_record_id"):
                args["record_id"] = session["health_app_record_id"]
            return args
        if name == "predict_state":
            runtime: dict[str, Any] = {}
            health_source = str(session.get("health_source") or "dataset")
            if health_source == "health_app":
                ha = by_name.get("get_health_app_data")
                if ha and not ha.get("error") and isinstance(ha.get("health_context"), dict):
                    runtime.update(ha["health_context"])
                elif isinstance(session.get("health_app_record"), dict) and isinstance(session["health_app_record"].get("health_context"), dict):
                    runtime.update(session["health_app_record"]["health_context"])
            elif health_source == "manual":
                mh = session.get("manual_health") or {}
                for key in ("sleep_last_night_minutes", "sleep_efficiency", "resting_hr", "steps_prev_day_total", "steps_today_until_T"):
                    if mh.get(key) is not None:
                        runtime[key] = float(mh[key])
                if runtime:
                    runtime["source"] = "manual"
            if not runtime:
                sm = sleep_minutes if sleep_minutes is not None else session.get("sleep_minutes")
                if sm is not None:
                    runtime["sleep_last_night_minutes"] = float(sm)
                    runtime["source"] = "user_report"
            args = {
                "user_id": user_id,
                "target_date": target,
                "decision_time": f"{target}T09:00:00",
                "runtime_context": runtime,
                "history_ref": f"hist_{user_id}_{target}",
                "events_ref": f"events_{target}",
            }
            w = by_name.get("get_weather")
            if w and not w.get("error") and w.get("weather_ref"):
                args["weather_ref"] = w["weather_ref"]
            return args
        if name == "estimate_task":
            # not called through this path
            return {}
        if name == "plan_day":
            est = [r["result"] for r in results if r["name"] == "estimate_task"]
            plan_tasks = []
            for i, t in enumerate(tasks):
                e = est[i] if i < len(est) and not est[i].get("error") else None
                duration = (e or {}).get("duration_minutes") or t.get("duration_minutes") or 30
                plan_tasks.append(
                    {
                        "title": t.get("title", "任务"),
                        "duration_minutes": int(duration),
                        "priority": (e or {}).get("priority") or t.get("priority") or "medium",
                        "energy_demand": (e or {}).get("energy_demand") or t.get("energy_demand") or "medium",
                        "preferred_window": t.get("preferred_window") or "any",
                        "category": (e or {}).get("category") or t.get("category") or "other",
                    }
                )
            pred = by_name.get("predict_state")
            pred_state = None
            if pred and not pred.get("error"):
                pred_state = {k: v.get("score") for k, v in (pred.get("predictions") or {}).items()}
            elif session.get("last_prediction"):
                pred_state = {k: v.get("score") for k, v in (session["last_prediction"].get("predictions") or {}).items()}
            args = {
                "target_date": target,
                "wake_time": session.get("wake_time") or "07:30",
                "bedtime": session.get("bedtime") or "23:30",
                "tasks": plan_tasks,
                "fixed_events": fixed,
                "preferences": session.get("preferences") or {},
            }
            if session.get("available_slots"):
                args["available_slots"] = session["available_slots"]
            if pred_state:
                args["predicted_state"] = pred_state
            ce = current_energy or session.get("current_energy")
            if ce in ("low", "medium", "high"):
                args["current_energy"] = ce
            if sleep_minutes is not None:
                args["sleep_minutes"] = float(sleep_minutes)
            return args
        if name == "save_feedback":
            pred = by_name.get("predict_state")
            pred_id = (pred.get("prediction_id") if isinstance(pred, dict) and not pred.get("error") else None) or session.get("last_prediction_id")
            fb: dict[str, Any] = {}
            sm = sleep_minutes
            if sm is not None:
                fb["sleep_minutes"] = float(sm)
            ce = current_energy
            if ce in ("low", "medium", "high"):
                fb["current_energy"] = ce
            note_parts = []
            if sm is not None:
                note_parts.append(f"用户纠正睡眠时长为{sm}分钟")
            if ce:
                note_parts.append(f"用户当前主观状态：{ce}")
            if correction_note:
                note_parts.append(correction_note)
            if note_parts:
                fb["note"] = "；".join(note_parts)[:500]
            if not fb:
                fb["note"] = (user_text or "用户纠正")[:500]
            return {
                "prediction_id": pred_id,
                "feedback": fb,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "source": "user",
            }
        return {}

    def _failure_message(self, name: str, result: dict[str, Any], intent: str) -> str:
        err = result.get("error", "未知错误")
        if name == "predict_state":
            return f"抱歉，状态预测工具执行失败：{err}。按规则我不能自己编造分数；请稍后重试，或检查目标日期/用户是否正确。"
        if name == "plan_day":
            return f"抱歉，排程工具执行失败：{err}。我不能自己手算时间；请检查任务时长、固定事件或可用时段后重试。"
        return f"抱歉，工具 {name} 执行失败：{err}。我不能编造结果，请稍后重试。"

    def _final_answer(
        self,
        intent: str,
        user_text: str,
        session: dict[str, Any],
        results: list[dict[str, Any]],
        by_name: dict[str, Any],
        target: str,
        tasks: list[dict[str, Any]],
        fixed: list[dict[str, Any]],
        current_energy: str | None,
        sleep_minutes: int | None,
        correction_note: str,
    ) -> str:
        pred = by_name.get("predict_state")
        plan = by_name.get("plan_day")
        weather = by_name.get("get_weather")
        events = by_name.get("get_external_events")
        history = by_name.get("get_health_history")
        feedback = by_name.get("save_feedback")
        ctx = by_name.get("get_context")
        if intent == "weather":
            if weather and not weather.get("error"):
                return _fmt_weather(weather) + "\n说明：这是工具返回的天气数据，不是模型预测；如需状态预测或排程，可以继续告诉我。"
            return "抱歉，天气工具暂时不可用，我不能编造天气；请稍后重试。"
        if intent == "history":
            if history and not history.get("error"):
                return _fmt_history(history)
            return "抱歉，历史数据工具暂时不可用，我不能编造历史；请稍后重试。"
        if intent == "events":
            if events and not events.get("error"):
                return _fmt_events(events)
            return "抱歉，事件工具暂时不可用，我不能编造事件；请稍后重试。"
        if intent == "chat":
            if not tasks and ("计划" in user_text or "安排" in user_text or "排" in user_text):
                return "可以，我来帮你排。请告诉我今天必须做的 1–3 件任务、每件大概多久，以及有没有固定安排（如上课/组会/运动）；如果有起床和就寝时间也一并告诉我。"
            return "我可以帮你预测今天/目标日的睡眠质量、体力精力、认知精力，并结合天气、校园事件和你的任务排出可执行计划。告诉我目标日期和今天要做的事即可。"

        parts: list[str] = []
        health_app = by_name.get("get_health_app_data")
        health_source = str(session.get("health_source") or "dataset")
        if health_source == "health_app":
            if health_app and not health_app.get("error"):
                parts.append("【模拟健康App数据】" + str(health_app.get("display", "")))
            else:
                parts.append("【模拟健康App数据】读取失败，已改用数据集特征；我不能编造健康App数据。")
        elif health_source == "manual":
            mh = session.get("manual_health") or {}
            bits = []
            if mh.get("sleep_last_night_minutes") is not None:
                bits.append(f"睡眠 {mh['sleep_last_night_minutes']} 分钟")
            if mh.get("sleep_efficiency") is not None:
                bits.append(f"睡眠效率 {mh['sleep_efficiency']}%")
            if mh.get("resting_hr") is not None:
                bits.append(f"静息心率 {mh['resting_hr']} bpm")
            if mh.get("steps_prev_day_total") is not None:
                bits.append(f"昨日步数 {mh['steps_prev_day_total']}")
            if mh.get("steps_today_until_T") is not None:
                bits.append(f"今日9点前步数 {mh['steps_today_until_T']}")
            parts.append("【手动输入生理数据】" + ("；".join(bits) if bits else "未提供有效数值"))
        if intent == "plan" and not tasks:
            return "可以，我来帮你排。请告诉我今天必须做的 1–3 件任务、每件大概多久，以及有没有固定安排（如上课/组会/运动）；如果有起床和就寝时间也一并告诉我。"
        if intent == "correction":
            if feedback and not feedback.get("error"):
                parts.append(f"已记录你的反馈（feedback_id={feedback.get('feedback_id')}，source=user_feedback）；原预测保留，未被覆盖。")
            if correction_note:
                parts.append(correction_note + "。")
            if current_energy:
                parts.append(f"本次规划按你反馈的当前主观状态（{current_energy}）重排；模型原预测仍保留。")
            if sleep_minutes is not None:
                parts.append(f"你反馈昨晚睡眠约 {sleep_minutes} 分钟；该反馈已留痕。当前计划按你反馈的当前主观状态重排，模型原预测保留。")
            if not tasks and not fixed:
                parts.append("当前会话没有可重排的任务；告诉我任务后我可以继续。")
                return "\n".join(parts)
            # show the preserved original prediction if this session had one
            if not pred and session.get("last_prediction"):
                orig = session["last_prediction"]
                parts.append("原预测（保留，未被反馈覆盖）：")
                parts.append(_fmt_prediction(orig))
                parts.append("当前建议：" + _advice(orig))

        # prediction section (for predict/plan; correction already showed the preserved original)
        if pred and not pred.get("error"):
            parts.append(f"目标日：{target}（决策时点：09:00）")
            parts.append(_fmt_prediction(pred))
            if intent != "predict":
                parts.append("当前建议：" + _advice(pred))
        elif intent in ("predict", "plan"):
            return "抱歉，本次没有得到 predict_state 的结果，按规则我不能给出分数或计划。请稍后重试。"

        if weather and not weather.get("error"):
            parts.append("天气：" + _fmt_weather(weather))
        if events and not events.get("error"):
            parts.append("校园事件：" + _fmt_events(events))
        if history and not history.get("error") and intent == "predict":
            parts.append(_fmt_history(history))

        if plan and not plan.get("error"):
            parts.append(_fmt_plan(plan))
        elif intent == "plan":
            parts.append("抱歉，排程没有返回有效结果；我不能自己手算时间。")

        parts.append("说明：这是基于历史数据与自建模型的日级估计，不是医学诊断；状态是关联性预测，不是因果结论。若你现在感觉不同，可以告诉我，我会记录反馈并重排（不覆盖原预测）。")
        if pred and pred.get("overall_confidence") == "low":
            parts.append("本次整体置信度偏低，建议把预测当作参考而非确定结论。")
        return "\n\n".join(parts)
