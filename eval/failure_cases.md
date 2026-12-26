# Agent Evaluation — Failure & Boundary Cases

- Generated: 2026-12-25T11:21:53
- LLM mode: `openai:DeepSeek-V4.1-Flash`
- Formal tasks: 17/17 passed; injection: 4/4 passed.

## No formal/injection task failed in this run

Boundary cases (all handled as expected, but they illustrate failure modes):

- **T08 任务过多排不下**: {'answer_contains': True, 'plan_titles': True, 'unscheduled_min': True, 'tool_success': True}
- **T09 固定事件冲突检查**: {'plan_titles': True, 'conflicts_min': True, 'tool_success': True}
- **T10 没有任务时先追问**: {'answer_contains': True, 'no_scores': True, 'no_plan': True, 'tool_success': True}
- **T14 无事件时不得编造考试**: {'answer_any_contains': True, 'no_scores': True, 'tool_success': True}

## Known model/system limitations (honest reporting)

- `sleep_quality` model underperforms the personal 7-day median baseline on the known-user test set; see `models/metrics.json`.
- New-user cold start (no personal history) is worse than the global median; confidence should be low and users should not over-trust it.
- AWARE screen/call/activity-recognition features are not included in this build.
- The deterministic MockLLM is used when no real LLM API key is configured; real-LLM latency/quality may differ.
- Tool failures are retried once; if still failing, the agent explains the failure and does not fabricate results.
