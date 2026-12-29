# Assumptions & Environment Notes

This file records every non-obvious assumption and workaround used to build the
project, as required by the project brief ("做合理假设并写进 ASSUMPTIONS.md").

## 1. Environment

- Working directory: `D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent`
- Python: `D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe` (Python 3.15.2)
- The requested miniconda "sklearn" environment is named **`sklearn-env`** on
  this machine; `conda run -n sklearn` does not exist.  All commands below use
  the direct interpreter path, which works even when conda env dirs are
  read-only.
- Installed packages used: numpy 2.5.5, pandas 3.1.0, joblib 1.6.0, PyYAML
  6.0.5, tzdata.  `scikit-learn` is installed in the env but **is not imported
  by the model code**; this follows the user's "不可以调用现有的机器学习算法
  包，而是要手写实现" requirement (same as 自己梳理.md tasks 2/3).
- `pytest` and `streamlit` are not installed in `sklearn-env`.  Tests use the
  standard-library `unittest`; the UI is a dependency-free web app built on
  `http.server` + vanilla HTML/CSS/JS (no Streamlit, no CDN).

## 2. Hand-written ML / numpy BLAS workaround

- Core algorithms are implemented from scratch in `src/ml/`:
  - weighted ridge regression (normal equations + own Gaussian-elimination
    solver);
  - histogram gradient-boosted regression trees (weighted SSE split search,
    native missing-value routing, early stopping);
  - baselines (global median, previous self-report, personal 7-day median,
    simple sleep+history rule);
  - metrics (MAE, RMSE, ±1 hit, low-score recall/precision, Spearman, coverage)
    implemented with numpy/pandas only.
- The `sklearn-env` numpy build crashes the process on BLAS-backed calls such
  as `A @ B`, `np.linalg.solve`, `np.corrcoef` and matplotlib rendering
  (`exit -1066598273`, `SEC_E_NO_CREDENTIALS`-like environment issue).  We
  therefore:
  - assemble normal equations with `np.einsum` and solve with a small
    hand-written Gaussian-elimination routine (`src/ml/linear.py`);
  - compute Spearman via ranks + elementwise sums (no `np.corrcoef`);
  - avoid importing matplotlib during training (`trainer.py` has
    `make_plots=False` by default);
  - generate report plots separately with `scripts/make_plots.py` under a
    separate Python that has a working matplotlib.  Plot generation is optional
    and does not affect training/eval/UI.
- The feature builder, GBDT, UI and evaluation all run in `sklearn-env`.

## 3. Data

- Source: Human Rhythms Dataset, `HAI-lab-UVA/Human-Rhythms-Dataset` (Zhao et
  al., IMWUT 2025, DOI 10.1145/3770698).  Downloads use `https://gh-proxy.com/`
  first, then direct GitHub; Git-LFS pointers are detected and re-fetched from
  the media endpoint.  Some LFS objects are absent; those files are recorded as
  missing, not saved as fake CSVs.
- Downloaded for this build (all 166 participants, 659 files, ~1.5 GB raw):
  Daily_Surveys, Fitbit Sleep_Summary, Fitbit Steps (minute-level, aggregated
  to participant-days), Heart_Rate_Summary, Weather (daily + hourly),
  University_Events, COVID_Data, Participant_Demographics.
- **Not included**: AWARE Screen/Calls/Activity-Recognition (raw files are
  ~440 MB+ and were deprioritized); no claim is made that they were used.
  COVID series ends 2022-01-13; later dates stay NaN (no back-fill).
- Data audit: 25,704 raw survey rows → 25,046 unique person-days; 592 duplicate
  groups (658 extra rows); 522 duplicate groups had conflicting main labels and
  are excluded from main training/evaluation. 165 participants total; 155 with
  ≥30 valid days enter the main split; 10 are demo-only.
- Split: 20% of eligible participants (31) are held out as new users; remaining
  124 known users are split by common calendar dates: train ≤ 2022-08-17,
  validation ≤ 2022-10-30, known-user test after that.  The late global segment
  contains 14 known users (452 rows) and 31 new users (755 rows; a few new
  users without late-segment rows fall back to their own last 15% of dates).
  This small known-user test size is a data-coverage limitation and is reported
  honestly.
- Labels are daily survey self-reports Q2/Q4/Q3 (1–5); no clinical measurement.
  Prediction time is fixed at 09:00 local time; no D-day survey labels, no D
  full-day weather, no future events/labels.

## 4. Demo dates, users, timezone

- Dataset replay uses **America/New_York** local time (UVA data); default demo
  "today"/target date is **2022-04-28** for user **a48** (sleep/steps/weather
  complete).  The UI lets the user pick any of 165 participants and any date;
  it suggests a date with sleep data.
- Live mode is supported: e.g. current/target `2026-12-25` fetches Open-Meteo
  forecast for Charlottesville and masks personal history older than 30 days
  (cold-start style), with low confidence warnings.
- "今天/明天/后天" map to the session's current date; explicit dates and
  "YYYY年M月D日" are parsed.  The model's 09:00 cutoff is enforced in
  `predict_state` (other decision times are rejected).
- Only the current authorized user is accessible; the UI passes one `user_id`
  per session.  Cross-user requests are blocked by guardrails and tool checks.

## 5. LLM interface

- **Host API auto-detection** (`src/agent/llm.py`): at startup the project checks
  process env (including project `.env`, gitignored), Windows **user** env, Windows
  **machine** env, and optionally DSH's local credential store
  `~/.dsh/.credentials.yaml` (`refs.TONGJI_AI_API_KEY`), then validates each
  candidate with `GET {base_url}/models`.  The first valid key is used; if none is
  valid, it falls back to deterministic MockLLM.  Run
  `python scripts/check_llm.py` to inspect status (keys are masked; no secret is
  printed or committed).
- **What was found on this host (2026-12-29)**:
  - `DEEPSEEK_API_KEY` exists in Windows **machine** environment, but the value
    was stored with **literal surrounding double quotes** (`"sk-…6491"`,
    37 chars; actual key 35).  Sending the quoted value produced HTTP 401 with
    `****491\" invalid`; the key itself is valid (GET `/models` → 200 after
    trimming quotes).
  - Fix in code: `normalize_api_key()` trims whitespace and surrounding
    single/double quotes for process env, Windows user/machine env, `.env`, and
    DSH refs; `_read_windows_env` now checks user env before machine env (matching
    Windows precedence for new processes).  `scripts/check_llm.py` now reports
    DEEPSEEK `valid=True`; auto mode selects official DeepSeek
    (`https://api.deepseek.com/v1`, `deepseek-chat`).  A single-turn function-call
    smoke test with the official endpoint passed.
  - DSH host credential `TONGJI_AI_API_KEY` (ends `ea18`) is also valid against
    `https://agi.tongji.edu.cn/v1`; model `DeepSeek-V4.1-Flash` supports
    OpenAI-compatible function calling.  It is the fallback if DeepSeek fails.
  - Historical 21-task evaluation (`eval/real/`) was run **before** this fix with
    TONGJI `DeepSeek-V4.1-Flash`; the full 21-task suite has not been re-run with
    official DeepSeek.  No key value is printed in logs/UI.
  - Recommended cleanup of the Windows value (quoted below without the secret):
    `[Environment]::SetEnvironmentVariable('DEEPSEEK_API_KEY', $v.Trim().Trim('"'), 'Machine')`
    from an elevated PowerShell, or `'User'` from a normal PowerShell; the project
    works either way because of `normalize_api_key()`.
- `.env` is supported for pinning a provider (`LLM_PROVIDER`, `LLM_API_KEY`,
  `DEEPSEEK_API_KEY`, `TONGJI_AI_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`); see
  `.env.example`.  `.env` is gitignored.
- `OpenAICompatibleLLM` uses urllib only (no SDK).  If a real call fails, the
  agent logs `llm_error` and falls back to MockLLM for that run
  (`llm_mode=mock_fallback`).  MockLLM remains the deterministic fallback and is
  used for unit tests (`llm=MockLLM()`).
- Evaluation supports `--llm auto|mock`: `eval/real/` contains the real host-LLM
  run, `eval/mock/` the deterministic MockLLM run (same 21 tasks).  Real-LLM
  latency is much higher than MockLLM; both are reported separately.
- The MockLLM is rule-based (intent/task/date parsing + tool sequencing); it
  never invents scores or schedule times.  It is a stand-in for the tool
  protocol, not a claim of LLM reasoning.

## 6. Agent design decisions

- Prediction time fixed 09:00; three targets separate; no hourly energy curve;
  no sleep-onset prediction; no causal/medical claims.
- `current_energy` (e.g. "我现在很累") is **not** a model feature; it is passed
  to `plan_day` as a planning override and recorded via `save_feedback`.
  `predict_state` marks unsupported `runtime_context` keys in
  `ignored_context`.
- `sleep_last_night_minutes` fills the model's sleep feature only when Fitbit
  is missing (source=user_report); when both exist and differ by >30 min, the
  Fitbit value is kept and the conflict is surfaced, never silently overwritten.
- Feedback never overwrites the original prediction; `save_feedback` stores a
  separate row.  No online retraining.
- Planner is deterministic; LLM never computes times/durations/conflicts.
  - default meals (12:00, 18:00) and 30-min wind-down before bedtime can be
    disabled via preferences;
  - tasks >90 min are split into blocks; breaks 10 min (15 min when high-demand
    and state is low);
  - high-demand tasks with state <2.2 and priority not high are suggested for
    deferral (unscheduled), high-demand with state <2.8 produce warnings;
  - available slots restrict task placement; fixed events are shown even if
    outside the window; overlapping fixed events are reported in `conflicts`;
  - no feasible/partial schedule returns `unscheduled` + alternatives, not a
    fake plan.
- Task duration priority: user > history (past plans) > template > LLM initial
  > 30 min fallback; validated 5–240 min.
- `get_weather` uses dataset archive for 2021-09-01..2023-01-16 (UVA); for live
  dates uses Open-Meteo forecast/archive, caches to `data/weather_cache/`, and
  `predict_state(weather_ref=...)` applies only D-1 daily + D 09:00 hourly.
- Guardrails: PII regex redaction (phone/ID/email/bank card), prompt-injection
  patterns (direct/role/other-user/unauthorized-tool), tool whitelist + JSON
  schema validation, tool-output neutralization, output check for PII/secrets/
  system-prompt fragments.  Logs redact PII and mask sensitive health/feedback
  values while keeping required keys.
- Retry: tool errors that are marked retryable are retried once; each attempt
  is logged.  Validation/whitelist errors are not retried.  If `predict_state`
  or `plan_day` still fails, the agent explains the failure and does not
  fabricate results.

## 6.5 Simulated health-app data & manual physiology modes

- `data/virtual_health/health_records.csv` (22,770 rows, 165 users, 2022-04-01..2022-05-08
  and 2026-12-01..2026-12-31) is **synthetic** data generated by
  `scripts/generate_virtual_health.py` (seed 20261225).  It is **not real
  participant data** and is **not used for model training**.  It exists only to
  simulate the agent reading a health app (sleep, resting HR, steps, HRV, etc.).
- New whitelisted tool `get_health_app_data` (9 tools total) randomly reads a
  record for the current user/target date (or a `record_id` supplied by the UI
  preview), and returns `health_context`.
- Workflow modes (`health_source`):
  - `dataset` (default): Human Rhythms dataset replay; optional user-reported
    sleep fills missing Fitbit sleep (source=user_report; conflicts keep Fitbit).
  - `manual`: user enters sleep minutes/efficiency/resting HR/steps; values go to
    `predict_state.runtime_context` with `source=manual`; no health-app tool.
  - `health_app`: agent calls `get_health_app_data`, then passes its
    `health_context` (source=health_app, record id) to `predict_state`.
- Explicit `manual`/`health_app` values override the dataset Fitbit fields for
  that prediction; differences are surfaced in `warnings` and
  `runtime_context_applied` (not silently hidden).  Model scores still come
  only from `predict_state`; synthetic values are shown in UI/logs as
  "模拟健康App" / "非真实数据".
- The UI offers a “模拟读取健康App数据” button (calls `/api/health-app` for a
  preview and passes `record_id` so the agent reads the same record), plus
  “手动输入生理数据” fields.  Extra fields (HRV/active minutes/screen minutes)
  are display-only and not model features.

## 6.6 Deployment / GitHub entry

- `start.py` is the recommended entry: checks model/data, fetches
  `dist/state_model_v2_bundle.zip` or the GitHub Release asset when missing,
  detects/configures the LLM API, then launches `app.py`.
- The repository includes `models/`, `data/processed/` (~27MB),
  `data/virtual_health/` and `dist/state_model_v2_bundle.zip` (~7.2MB) so a plain
  `git clone` works without training.  `data/raw/` (~1.35GB), `.env`,
  `data/agent.db`, `data/weather_cache/`, `data/tmp/`, `co/` are gitignored.
- The UI **⚙ 设置 / API** panel and `start.py --setup` can validate and save an
  API key to the local gitignored `.env` (only the last 4 characters are shown);
  `/api/setup/api` hot-reloads the agent.  `/api/setup/fetch-model` fetches the
  bundle.  No key is returned to the browser, logged or committed.
- `scripts/export_release.py` builds the bundle + `models/tool_manifest.json`
  (9 tool schemas + model artifact interface); `scripts/fetch_model.py` resolves
  `--url/--bundle` → `MODEL_BUNDLE_URL` → `assets.bundle_url` → local `dist/` →
  GitHub Release, rejects path traversal, and writes `models/.bundle_info.json`.
- Upload steps for a first-time GitHub user are in `docs/GitHub上传指南.md`.

## 7. Known limitations / gaps

- Sleep-quality v2 is a GBDT + personal-14-day-median hybrid (85%/15%) and
  still underperforms the personal 7-day median baseline on the known-user test
  (0.560 vs 0.522 ppMAE; v1 was 0.563).  Physical/cognitive models beat the
  baseline.  Pure personal baseline was never selected as the warm predictor
  because the assignment requires the self-built model to be actually used; the
  validation gap (pure 14-day median 0.434 vs hybrid 0.488) is reported honestly.
- New-user cold start is served by the training global median (v2: 0.779 /
  0.557 / 0.552 ppMAE; v1 was 0.928 / 0.660 / 0.716).  This is a population
  prior, not personalized prediction; confidence is lowered and the UI warns.
  Context-only cold-start models did not beat the global median on
  history-masked validation.
- Known-user test has only 14 participants / 452 rows because many participants
  ended before the late global date segment.  This makes per-person metrics
  noisy; a larger per-participant time split is a recommended improvement.
- AWARE screen/call/activity-recognition features are absent; weather/event
  increments are not ablated separately (only feature importance).
- The host `DEEPSEEK_API_KEY` was stored with literal surrounding quotes
  (`"sk-…6491"`) and therefore returned 401 before normalization; after
  `normalize_api_key()` it is valid.  Historical real-LLM evaluation used the
  DSH host gateway `https://agi.tongji.edu.cn/v1` / `DeepSeek-V4.1-Flash`; the
  official DeepSeek endpoint passed a single-turn tool-call smoke test, but the
  full 21-task suite was not re-run with it.  API quality/latency comparisons
  between the two gateways remain untested.
- Real-LLM and MockLLM results differ; both are reported separately.  MockLLM
  100% on the task set should not be read as real-LLM accuracy.
- `data/virtual_health/` is synthetic and not used for training; it is a
  simulation of a health-app integration, not real health data.
- The UI uses a custom stdlib server instead of Streamlit because Streamlit is
  not installed in `sklearn-env`; it still satisfies the unified-entry and
  full-flow display requirements.
- Report/video/team contribution statement are left for the user to finalize
  (per the brief); drafts/templates are in `docs/`.
