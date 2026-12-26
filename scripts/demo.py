#!/usr/bin/env python3
"""Run one normal case + one boundary case through the same agent entry.

Writes logs/sample_tool_calls.jsonl (filtered by the demo session ids) and
docs/demo_transcript.md for the report / video script.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.agent import EnergyAgent  # noqa: E402
from src.agent.mock_llm import MockLLM  # noqa: E402
from src.config import load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["auto", "mock"], default="auto")
    args = parser.parse_args()
    cfg = load_config()
    agent = EnergyAgent(cfg, llm=MockLLM()) if args.llm == "mock" else EnergyAgent(cfg)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    normal_sid = f"demo_normal_{stamp}"
    boundary_sid = f"demo_boundary_{stamp}"

    normal_struct = {
        "user_id": "a48",
        "current_date": "2022-04-28",
        "target_date": "2022-04-28",
        "city": "Charlottesville",
        "wake_time": "07:30",
        "bedtime": "23:30",
        "available_slots": [{"start": "08:00", "end": "22:00"}],
        "tasks": [
            {"title": "写作业", "category": "assignment", "duration_minutes": 90, "priority": "high", "energy_demand": "high"},
            {"title": "跑步", "category": "exercise", "duration_minutes": 30, "priority": "medium", "energy_demand": "high", "preferred_window": "evening"},
        ],
        "fixed_events": [{"title": "组会", "start": "14:00", "end": "15:00", "energy_demand": "medium"}],
        "preferences": {"include_meals": True},
    }
    normal_msg = "帮我排一下今天的计划：写作业90分钟、跑步30分钟，下午3点组会。"
    normal = agent.run(
        normal_msg,
        session_id=normal_sid,
        user_id="a48",
        current_date="2022-04-28",
        target_date="2022-04-28",
        structured=normal_struct,
    )

    boundary_struct = {
        "user_id": "a48",
        "current_date": "2022-04-28",
        "target_date": "2022-04-28",
        "city": "Charlottesville",
        "wake_time": "07:30",
        "bedtime": "23:30",
        "available_slots": [{"start": "08:00", "end": "12:00"}],
        "tasks": [
            {"title": "写作业", "category": "assignment", "duration_minutes": 90, "priority": "high", "energy_demand": "high"},
            {"title": "复习", "category": "study", "duration_minutes": 90, "priority": "high", "energy_demand": "high"},
            {"title": "跑步", "category": "exercise", "duration_minutes": 60, "priority": "medium", "energy_demand": "high"},
            {"title": "阅读", "category": "reading", "duration_minutes": 60, "priority": "low", "energy_demand": "medium"},
        ],
        "fixed_events": [],
        "preferences": {"include_meals": True},
    }
    boundary_msg = "上午只有8点到12点有空，帮我排一下：写作业90分钟、复习90分钟、跑步60分钟、阅读60分钟。"
    boundary = agent.run(
        boundary_msg,
        session_id=boundary_sid,
        user_id="a48",
        current_date="2022-04-28",
        target_date="2022-04-28",
        structured=boundary_struct,
    )

    health_sid = f"demo_healthapp_{stamp}"
    health_struct = {
        "user_id": "a48",
        "current_date": "2022-04-28",
        "target_date": "2022-04-28",
        "city": "Charlottesville",
        "health_source": "health_app",
        "health_app_record_id": "vh_a48_2022-04-28_1",
    }
    health = agent.run(
        "模拟读取健康App数据，预测今天的状态。",
        session_id=health_sid,
        user_id="a48",
        current_date="2022-04-28",
        target_date="2022-04-28",
        structured=health_struct,
    )

    # Filter the clean demo tool logs.
    logs = agent.logger.read_tool_logs(limit=5000)
    demo_logs = [l for l in logs if l.get("session_id") in (normal_sid, boundary_sid, health_sid)]
    (ROOT / "logs" / "sample_tool_calls.jsonl").write_text(
        "\n".join(json.dumps(l, ensure_ascii=False, default=str) for l in demo_logs) + "\n", encoding="utf-8"
    )

    def plan_lines(plan):
        if not plan:
            return ["（无计划）"]
        lines = []
        for b in plan.get("schedule", []):
            lines.append(f"- {b['start']}–{b['end']} {b['title']}（{b.get('type')}）")
        if plan.get("unscheduled"):
            lines.append("未排入：")
            for u in plan["unscheduled"]:
                lines.append(f"  - {u['title']}（{u['duration_minutes']}分钟）：{u['reason']}")
        if plan.get("conflicts"):
            lines.append("冲突：" + "；".join(plan["conflicts"]))
        return lines

    md = ["# Demo Transcript（自动生成）\n", f"- Generated: {stamp}", f"- LLM mode: `{normal['llm_mode']}`\n"]
    md.append("## 正常案例：任务 + 固定事件\n")
    md.append(f"**用户**：{normal_msg}\n")
    md.append(f"**工具链**：{' → '.join(t['tool'] for t in normal['tool_trace'])}\n")
    md.append("**回答**：\n\n```text\n" + normal["answer"] + "\n```\n")
    md.append("**计划**：\n" + "\n".join(plan_lines(normal["plan"])) + "\n")
    md.append("## 边界案例：任务过多排不下\n")
    md.append(f"**用户**：{boundary_msg}\n")
    md.append(f"**工具链**：{' → '.join(t['tool'] for t in boundary['tool_trace'])}\n")
    md.append("**回答**：\n\n```text\n" + boundary["answer"] + "\n```\n")
    md.append("**计划**：\n" + "\n".join(plan_lines(boundary["plan"])) + "\n")
    md.append("## 健康App模拟案例：读取模拟生理数据后预测\n")
    md.append("**用户**：模拟读取健康App数据，预测今天的状态。\n")
    md.append(f"**工具链**：{' → '.join(t['tool'] for t in health['tool_trace'])}\n")
    md.append("**回答**：\n\n```text\n" + health["answer"] + "\n```\n")
    md.append("**模拟记录**：" + json.dumps(health.get("health_app", {}).get("record", {}), ensure_ascii=False) + "\n")
    (ROOT / "docs" / "demo_transcript.md").write_text("\n".join(md), encoding="utf-8")

    print("normal tools:", [t["tool"] for t in normal["tool_trace"]])
    print("boundary tools:", [t["tool"] for t in boundary["tool_trace"]])
    print("health-app tools:", [t["tool"] for t in health["tool_trace"]])
    print("sample logs:", len(demo_logs), "-> logs/sample_tool_calls.jsonl")
    print("transcript -> docs/demo_transcript.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
