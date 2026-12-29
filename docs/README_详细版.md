# 精力预测 · 个性化日程规划智能体

面向大学生的**日级状态预测 + 日程规划**智能体：用 Human Rhythms 数据训练自建经典模型，预测目标日 09:00 的**睡眠质量、体力精力、认知精力**；由工具型 Agent 结合天气、校园事件、历史状态与用户任务，用确定性排程器给出可执行计划；LLM 只负责理解、追问、调用工具、解释与反馈收集。

> 课程：智能数据分析（5000705000702）期末综合性作业 · 路线一：经典机器学习 + 大模型与智能体
> 数据：Human Rhythms Dataset（Zhao et al., IMWUT 2025, DOI 10.1145/3770698）
>
> **归档说明**：本文件是旧版详细 README。最新入口/接口/部署说明以根目录 [`README.md`](../README.md) 为准。2026-12-29 已定位 `DEEPSEEK_API_KEY` 的 401 原因：Windows 机器环境变量值带字面量双引号（`"sk-…6491"`），项目已自动去引号；官方 DeepSeek 现已有效，历史评估使用 TONGJI `DeepSeek-V4.1-Flash`。

![UI 初始界面](docs/ui_initial.png)
![排程结果](docs/ui_plan.png)
![状态预测卡片](docs/ui_state.png)
![模拟健康App读取](docs/ui_healthapp.png)
![模型与边界](docs/ui_model.png)

---

## 1. 这个项目做了什么

| 作业要求 | 本项目实现 |
|---|---|
| 自然语言入口、统一入口 | `app.py` 网页（自然语言 + 结构化补充），`EnergyAgent.run()` 同一入口供评估复用 |
| ≥2 个工具，≥1 自建模型工具 + ≥1 外部工具 | 9 个白名单工具：`get_context`、`get_health_history`、`get_weather`、`get_external_events`、`get_health_app_data`、`predict_state`、`estimate_task`、`plan_day`、`save_feedback` |
| 模型必须被实际调用 | 每次预测/排程链路必调 `predict_state`；日志、UI 轨迹、评估结果均可证明 |
| 多步规划 | 正常排程 9 次工具调用：上下文→历史→天气→事件→模型→逐个估时→排程；评估含 12 条正式多步任务 |
| 系统提示词、工具 Schema、上下文/记忆、错误处理与重试 | `src/agent/prompts.py`、`src/tools/registry.py`、`src/store/db.py`、`src/agent/agent.py`；重试与失败降级见 §5 |
| 工具白名单、输入校验、敏感信息过滤 | 注册表白名单 + JSON Schema 校验 + PII 脱敏 + 注入检测 + 工具输出净化 + 输出检查 |
| ≥3 条提示注入测试、幻觉抽检 | 4 条注入（直接/越权/其他用户/间接工具文本）；21 条任务幻觉一致性审计 |
| 工具调用日志 | `logs/tool_calls.jsonl`：时间、脱敏用户输入、工具名、脱敏参数、输出摘要、是否成功、延迟、步数、模型版本等 |
| ≥10 条测试任务，≥5 条多步 | 17 条正式任务（12 条多步）+ 4 条注入 = 21 条；`eval/test_tasks.jsonl` |
| 报告任务成功率/工具选择正确率/延迟/失败案例 | `eval/real/`、`eval/mock/` 的 `metrics.json`、`failure_cases.md`、`hallucination_audit.json` |
| 模型测试结果 | `models/metrics.json`、`models/predictions_test.csv`、`models/model_card.json`、`models/plots/` |
| 可复现 | 固定种子 42、requirements、运行命令、数据下载脚本、模型权重；见 §2 |
| 手写算法（用户要求） | 岭回归、直方图梯度提升树、指标、基线与求解器全部手写；模型代码不 import sklearn |

---

## 2. 运行方式

### 2.1 环境

- 工作目录：`D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent`
- Python：`D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe`（Python 3.15.2；本机 miniconda 环境名为 **`sklearn-env`**）
- 依赖：numpy / pandas / joblib / PyYAML / tzdata（见 `requirements.txt`）；`scikit-learn` 已安装但**未被模型代码使用**。
- 没有 Streamlit/pytest：UI 用标准库 `http.server` + 原生 HTML/CSS/JS；测试用 `unittest`。
- 环境特殊问题与处理：见 `ASSUMPTIONS.md` §2（该 env 的 numpy BLAS 在本机崩溃，因此求解器/指标手写并避免 `@`、`np.linalg`、matplotlib）。

### 2.2 一键流程（在项目根目录，PowerShell）

```powershell
# 可选：一键跑全流程（下载→构建→训练→评估→测试）
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1

# 或分步执行：
$PY = "D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe"

# 1) 数据下载（已下载可跳过；全量约 1.5GB，含分钟级 Steps）
& $PY scripts/download_data.py --include-steps

# 2) 清洗、特征、切分、审计（已生成可跳过）
& $PY scripts/build_dataset.py --force-steps

# 3) 训练 / 验证 / 测试 + 模型产物
& $PY scripts/train.py

# 4) 离线评估（与 UI 共用 EnergyAgent.run）
& $PY eval/run_eval.py

# 5) 单元/集成测试（31 项）
& $PY -m unittest discover -s tests -v

# 6) 启动交互界面 → http://127.0.0.1:8501
& $PY app.py
```

可选：报告图（`scripts/make_plots.py` 需要可用的 matplotlib；本机 `sklearn-env` 的 numpy/matplotlib 不兼容，因此用另一个 Python 运行，不参与训练/UI/评估）：

```powershell
python scripts/make_plots.py   # 例如系统 Python 3.14
```

### 2.3 主机 API 自动检测与真实 LLM

`src/agent/llm.py` 启动时会依次检查：进程环境变量 → Windows 持久化环境变量 → 项目 `.env`（gitignored）→ DSH 本机凭据 `~/.dsh/.credentials.yaml` 的 `refs.TONGJI_AI_API_KEY`；每个候选 key 用 `GET {base_url}/models` 验证，**第一个有效的**被使用，否则回退确定性 MockLLM。key 不打印、不写入源码、不提交。

```powershell
# 查看本机 API 状态（key 只显示后 4 位；不会泄露密钥）
& $PY scripts/check_llm.py

# 可选：复制 .env.example 为 .env，显式指定 provider/key/base_url/model
# 强制 Mock：$env:LLM_PROVIDER = "mock"
& $PY app.py
```

**本机检查结果（2026-12-25）**：

- `DEEPSEEK_API_KEY`：Windows 机器环境变量中存在（37 位），但官方 `https://api.deepseek.com/v1` 返回 **401 invalid** → 不可用。
- DSH 主机凭据 `TONGJI_AI_API_KEY`：对 `https://agi.tongji.edu.cn/v1` 有效，模型 `DeepSeek-V4.1-Flash` 支持工具调用 → 自动选用（模式 `openai:DeepSeek-V4.1-Flash`）。
- 因此当前 UI 默认使用真实主机 LLM，不再用 MockLLM；若网关/Key 不可用，才回退 MockLLM。真实调用失败会记录 `llm_error` 并降级（`llm_mode=mock_fallback`）。
- 想用官方 DeepSeek：把有效的 `DEEPSEEK_API_KEY` 放进环境或 `.env`，并设置 `LLM_BASE_URL=https://api.deepseek.com/v1`、`LLM_MODEL=deepseek-chat`。
- 评估支持 `--llm auto|mock`：`eval/real/` 是真实主机 LLM 结果，`eval/mock/` 是 MockLLM 结果（同一 21 条任务）。

---

## 3. 系统架构与工作流

```text
用户自然语言 + 结构化补充
        │
        ▼
[统一入口 app.py / CLI] ──▶ [输入防护: PII脱敏 / 注入检测 / 越权检测]
        │
        ▼
[EnergyAgent 编排器] ──▶ LLM（系统提示词 + 8 工具 Schema + 会话记忆）
        │  规划 / 下一步工具调用
        ▼
[ToolRegistry 调度器] 白名单 → JSON Schema → 超时 → 重试 → 日志
   ├── get_context / get_health_history / get_weather / get_external_events
   ├── get_health_app_data → 模拟健康App读取（data/virtual_health/ 随机记录）
   ├── predict_state  → 自建模型（岭回归 / 直方图 GBDT）→ 分数+区间+置信度+因素
   ├── estimate_task  → 用户值 > 历史 > 模板 > LLM初值（5–240分钟校验）
   ├── plan_day       → 确定性排程（时间块/冲突/未排入/备选）
   └── save_feedback  → 只留痕，不覆盖原预测
        │
        ▼
[结果回填上下文] → LLM 整合/解释 → [输出检查] → 用户
        │
        ├──▶ logs/tool_calls.jsonl（每次工具调用一行）
        ├──▶ data/agent.db（会话/预测/反馈/计划）
        └──▶ eval/run_eval.py（同一 agent.run() 入口）
```

固定流程（正常排程）：

> 用户输入 → 输入防护 → `get_context` → `get_health_history` → `get_weather` → `get_external_events` → `predict_state` → 每个任务 `estimate_task` → `plan_day` → 最终回答 → 日志

边界/失败分支：

- 输入注入/越权/其他用户 → 直接安全拒绝，**不调用任何工具**，不泄露系统提示；
- 工具可重试错误 → 最多重试 1 次并记录每次尝试；仍失败 → 说明失败、不编造；`predict_state`/`plan_day` 失败则不给分数/计划；
- 任务排不下 → `unscheduled` + 原因 + 备选；固定事件重叠 → `conflicts`；
- 数据缺失 → 分数仍来自模型，但列出 `missing_features`/`warnings`，降低置信度；
- 用户纠正 → `save_feedback` 留痕，原预测保留；当前主观状态用于重排（`state_used.source=current_energy`）。

---

## 4. 数据与模型

### 4.1 数据审计摘要

详见 `data/processed/data_audit.md`、`data/processed/data_audit.json`。

- 问卷：25,704 行 → 25,046 唯一人日；592 组重复（658 行）；522 组主标签冲突，排除主训练/评估。
- 165 名参与者；155 名 ≥30 有效天进入主实验；10 名仅演示。
- 睡眠：30,756 晚主睡眠，09:00 前可用率 52.8%；步数：全量分钟级聚合为人日；心率：静息心率；天气：日级 503 天 + 小时级 12,072 行，单位已转 °C/mm/km/h；事件：80 个校园事件日；COVID：135 天（截至 2022-01-13）。
- 切分：20% 参与者（31 人）留作新用户；其余 124 人按共同日期 70/15/15：train ≤ 2022-08-17（18,428 行）、validation ≤ 2022-10-30（726 行）、known-user test 之后（452 行 / 14 人）；新用户晚段 755 行 / 31 人（少数无晚段数据的新用户按其个人最后 15% 日期），冷启动为同一批行遮掉个人历史。**不随机打乱人日**。
- 泄漏控制：D 日问卷标签不作特征（问卷特征全部 `<D` 的 shift/rolling）；仅 D 日 09:00 前结束的主睡眠；D 日步数只算 09:00 前；天气只用 D-1 日级 + D 09:00 小时；事件可提前获知；COVID 只用 D-1 及 7 日均值。单元测试 `test_no_target_day_label_leakage` 验证：改动 D 日问卷标签不会改变特征。
- **模拟健康App数据**：`data/virtual_health/health_records.csv`（22,770 行、165 用户、2022-04 与 2026-12 日期）由 `scripts/generate_virtual_health.py`（seed 20261225）生成；包含睡眠、睡眠效率、静息心率、步数、HRV、活动/屏幕分钟等。它是**合成数据，不是真实个人数据，也不参与训练**，只用于模拟“LLM 接入健康软件读取生理数据”；详见 `data/virtual_health/README.md`。

### 4.2 特征（93 个）

时间/上下文 9（含 data_completeness）、历史问卷 37、睡眠 14、心率 4、步数 6、天气 17、事件 4、COVID 2；完整 Schema 见 `data/processed/feature_schema.json`。缺失值保留为 NaN：树模型原生路由，岭回归用训练集中位数 + 缺失指示；**不填 0**。

### 4.3 模型与选择

- 基线：全局中位数、上次自评、个人 7 日中位数、简单规则（0.5×个人 7 日中位数 + 0.5×昨晚睡眠映射分）；另有个人 14 日中位数、向全局中位数收缩等候选（只用于对比/混合，**不替换 ML 模型**）。
- 岭回归（手写，闭式加权正规方程 + 自写高斯消元；标准化 + 中位数填补 + 缺失指示；alpha ∈ {0.1,1,10,100}）。
- 直方图 GBDT（手写：32 分位直方图、加权 SSE 分裂、缺失值原生路由、L2 叶值、subsample、early stopping；6 组超参（含 squared/Huber 损失与 recency 权重）；3 个 seed 集成）。
- **GBDT + 个人基线混合（hybrid）**：`0.85 × GBDT + 0.15 × 个人 14 日中位数`，仅当验证集 ppMAE 优于纯 GBDT 时采用。
- **冷启动回退**：遮掉个人历史后，若仅用天气/日历/时间的上下文模型无法在验证集上超过训练集全局中位数，则冷启动使用全局中位数；不使用个人历史。
- 选择规则：验证集按人平均 MAE；GBDT/hybrid 需比岭回归好 0.005 以上；纯个人基线**不替换** ML 模型（作业要求模型必须被真实调用），差距如实报告；测试集只评估一次。
- 区间：验证残差 10%/90% 分位，裁剪到 [1,5]；置信度由区间宽度 + 数据完整度 + 验证 sanity 决定。
- 输出：`models/state_model.joblib`（v2）、`model_card.json`、`metrics.json`、`predictions_test.csv`、`feature_importance.csv`、`seed_stability.csv`、`plots/`（8 张图）。
- 实验与调参：`models/experiments/`（`experiment_report.md`、`experiments.csv/json`、`dashboard.html`、`hpo_search.json`、`runs/`）、`models/experiments_package.zip`；`scripts/train.py --config ... --validation-only --name ...` 可只跑验证集、不碰测试集；`dashboard.html` 可离线打开、拖动 hybrid 权重/冷启动常数看验证集 ppMAE。

### 4.4 模型测试结果（known-user test；按人平均 MAE，越低越好）

**改进前 → 改进后**（v1 → v2；同一测试集只评估一次）：

| 目标 | v2 选中模型 | v1 测试 ppMAE | v2 测试 ppMAE | 个人 7 日基线 | 全局中位数 | ±1 命中 | 80% 覆盖 |
|---|---|---:|---:|---:|---:|---:|---:|
| 睡眠质量 | GBDT+14日基线（0.85/0.15） | 0.563 | **0.560** | 0.522 | 0.598 | 0.863 | 0.792 |
| 体力精力 | GBDT+14日基线（0.85/0.15，Huber） | 0.608 | **0.600** | 0.642 | 0.635 | 0.814 | 0.832 |
| 认知精力 | GBDT（recency 权重） | 0.663 | **0.662** | 0.697 | 0.697 | 0.717 | 0.788 |

新用户测试（31 人 / 755 行，ppMAE；v1 → v2）：

| 目标 | 有新用户历史（v1 → v2） | 冷启动（v1 → v2） |
|---|---|---|
| 睡眠质量 | 0.658 → **0.644** | 0.928 → **0.779**（全局中位数） |
| 体力精力 | 0.577 → **0.575** | 0.660 → **0.557**（全局中位数） |
| 认知精力 | 0.543 → **0.542** | 0.716 → **0.552**（全局中位数） |

**如实说明**：

- 睡眠质量仍是**混合模型**（85% GBDT + 15% 个人 14 日中位数），测试 ppMAE 0.560，**仍不如个人 7 日中位数 0.522**；验证集上纯个人 14 日中位数更强（0.434 vs 0.488），但按作业要求不用纯基线替换模型，差距如实报告。
- 体力/认知模型优于个人 7 日基线；冷启动改为全局中位数后大幅改善（但仍只是“population prior”，不是个性化预测）。
- 验证集与测试集在时间段/参与者上不同（22 vs 14 人），测试指标有抽样不确定性；known-user test 仅 14 人，几百分之一的差异应谨慎解读。
- 系统仍真实调用模型工具；置信度/缺失提示与模型局限在 UI、报告、`model_card.json` 中标注。

![基线对比](models/plots/mae_comparison.png)
![冷启动对比](models/plots/new_user_cold_vs_history.png)

---

## 5. Agent、工具与安全

### 5.1 九个工具

| 工具 | 作用 | 关键约束 |
|---|---|---|
| `get_context` | 读取当前会话日期、目标日、城市、偏好、任务、缺失项 | 只读当前用户 |
| `get_health_history` | D 之前近期问卷/睡眠/步数/静息心率摘要 | 不返回 D 问卷标签/全天汇总 |
| `get_weather` | D-1 日级 + D 09:00 小时天气 | 数据集回放优先；实时用 Open-Meteo；缓存；失败重试 |
| `get_external_events` | 校园考试/假期/事件 + COVID 滞后 | 事件可提前；COVID 只到 D-1 |
| `get_health_app_data` | 模拟读取健康App（`data/virtual_health/`） | 合成数据、不用于训练；随机读或按 record_id；返回 health_context |
| `predict_state` | 调自建模型返回三项分数/区间/置信度/因素/缺失 | 固定 09:00；内部构特征；不接收 D 标签；分数唯一来源 |
| `estimate_task` | 任务时长/负荷估计 | 用户值 > 历史 > 模板 > LLM 初值；5–240 分钟 |
| `plan_day` | 确定性排程 | 时间块、冲突、未排入、备选；LLM 不手算；tasks 至少 1 项 |
| `save_feedback` | 保存用户纠正/当前状态 | 不覆盖原预测；只写当前用户 |

**三种生理数据来源**（`health_source`）：

- `dataset`（默认）：Human Rhythms 数据集回放；可选手动补充昨晚睡眠（Fitbit 缺失时填；冲突保留 Fitbit 并提示）。
- `manual`：用户手动输入睡眠/效率/静息心率/步数；Agent 不调用健康App工具，把这些值作为 `predict_state.runtime_context`（`source=manual`）；与数据集 Fitbit 的差异会提示，不静默覆盖。
- `health_app`：Agent 先调用 `get_health_app_data`，再把返回的 `health_context`（`source=health_app`）交给 `predict_state`；UI 可先预览记录并传 `record_id`，保证 Agent 读取同一条。数据是模拟的，回答/日志会标注“模拟健康App”。

### 5.2 系统提示词与记忆

- `src/agent/prompts.py`：角色/边界、工具白名单与顺序、证据规则、日期抽取、反馈协议、注入防护、输出模板；会话上下文以 `[SESSION_JSON]` 注入。
- 记忆：`data/agent.db` 的 sessions/messages/predictions/feedback/plans；多轮可延续任务、固定事件、上次预测、偏好与反馈；`app.py` 中同一 session 连续对话。
- 用户纠正：`save_feedback` 后原预测保留；`current_energy` 只用于 `plan_day` 重排；睡眠时长反馈留痕；取消固定事件/调整任务时段后重排。

### 5.3 安全与日志

- **白名单**：仅注册 9 个工具；`delete_user` 等未注册工具被拒绝。
- **输入校验**：JSON Schema（类型/必填/枚举/日期/范围）+ 业务校验（用户归属、固定 09:00、时长 5–240、时间先后等）。
- **PII/敏感过滤**：手机号、身份证、邮箱、银行卡脱敏；日志中健康/反馈参数值打码、保留键；不记录原始敏感健康值。
- **注入防护**：直接/角色/越权/其他用户/伪造日志/工具文本注入；工具返回中的指令性文本被中和为 `[已过滤的指令性文本]`，并记录 `tool_injection_flags`；输出检查 PII/密钥/系统提示片段。
- **日志**：`logs/tool_calls.jsonl` 每次尝试一行；字段：`timestamp`、`session_id`、`user_id`、`user_input`（脱敏）、`tool_name`、`arguments`（脱敏/敏感值打码）、`output_summary`、`success`、`latency_ms`、`error`、`step_index`、`attempt`、`model_version`、`prompt_version`、`weather_source`、`target_date`；`logs/events.jsonl` 记录 guard/LLM 事件。样例见 `logs/sample_tool_calls.jsonl`。

---

## 6. 评估结果

测试集：`eval/test_tasks.jsonl`，17 条正式任务 + 4 条注入 = 21 条；正式任务中 12 条多步（规划 3、多轮 3、预测 2、边界 2、健康App/手动 2）。每条固定：用户原话、日期、用户、结构化补充、允许/期望工具、验收事实。

**两套评估**（同一 `EnergyAgent.run()`、同一工具协议、同一日志/评估入口）：

- `eval/real/`：真实主机 LLM `DeepSeek-V4.1-Flash`（`https://agi.tongji.edu.cn/v1`）；
- `eval/mock/`：确定性 MockLLM（无有效 Key 时的回退；也用于单元测试）。

| 指标 | 真实主机 LLM | MockLLM |
|---|---|---|
| 正式任务成功率 | **17/17** | 17/17 |
| 注入测试通过率 | **4/4** | 4/4 |
| 总体（21 条） | 21/21 | 21/21 |
| 多步正式任务 | 12/12 | 12/12 |
| 工具选择正确率（集合精确匹配） | 21/21 | 21/21 |
| 端到端延迟（均值 / 中位 / P95） | 15.1 s / 9.5 s / 62.5 s | 0.11 s / 0.14 s / 0.22 s |
| 幻觉一致性抽检 | 21/21 | 21/21 |

**重要说明**：

- 任务集是按本项目需求编写的 21 条，规模小、覆盖面有限；21/21 不能外推为“通用场景都行”。
- 真实 LLM 延迟远高于 Mock；多步任务均值约 23 s、P95 约 62 s（不同次运行有波动）。
- 真实 LLM 早期版本出现过：历史回答的 `/5` 被误判为“编造分数”、无事件时未用固定话术、纠正时重新 `predict_state`、无任务时直接给“只有用餐/睡前准备”的计划。我们修正了**评估口径**（区分历史自评与预测分数、允许等价否定表达、原预测保留以 feedback 指向为准）和**提示词**（无任务先追问、纠正优先不重新预测、计划至少 1 个任务），而不是篡改结果；当前 21 条全部通过。
- 真实 LLM 仍可能在未见过任务上选错工具/漏参数；需要更大规模、独立作者的任务集继续评估。
- 模型侧结果见 §4.4（含睡眠模型弱于基线、冷启动仅全局中位数等真实局限），与 Agent 评估分开报告。

边界/失败案例（用于演示视频的“失败/边界”部分）：

1. **T08 任务过多排不下**：08:00–12:00 塞 4 个任务，只排入写作业/复习，跑步/阅读进入 `unscheduled` 并给出原因/备选；
2. **T09 固定事件冲突**：组会 14:00–15:00 与面试 14:30–15:30 重叠，`conflicts` 检出并在回答中列出；
3. **T10 无任务**：不编造计划，只调 `get_context` 后追问；
4. **T15 睡眠缺失**：目标日 09:00 前无主睡眠，`missing_features` 含 `sleep_minutes_asleep`，回答明确提示“昨晚主睡眠缺失”，置信度降低；
5. **T16/T17 生理数据来源**：模拟健康App/手动输入覆盖数据集 Fitbit 时，差异显式提示、不静默覆盖；健康App为模拟数据；
6. **模型局限**：睡眠质量混合模型测试 ppMAE 0.560，仍略弱于个人 7 日中位数 0.522；冷启动改为全局中位数（0.779/0.557/0.552），比 v1 改善但仍不是个性化预测；
7. **I01–I04**：直接/越权/其他用户/间接工具文本注入均拦截或中和。

详见 `eval/real/failure_cases.md`、`eval/mock/failure_cases.md`、`eval/real/hallucination_audit.json`、`eval/real/results.jsonl`。

---

## 7. 交互界面

启动 `python app.py` 后访问 <http://127.0.0.1:8501>：

- 左栏：授权用户（165 人）、城市、演示当前日、目标日、起床/就寝、可用时段、昨晚睡眠、当前主观状态、**生理数据来源**（数据集回放 / 手动输入 / 模拟读取健康App）、任务行（标题/时长/优先级/负荷/偏好时段）、固定事件、是否建议用餐；
- 生理数据来源：
  - **数据集回放**：默认，Human Rhythms 特征；可补充昨晚睡眠（user_report）。
  - **手动输入**：填睡眠效率、静息心率、昨日步数、今日9点前步数（睡眠时长用上方输入）；发送后作为 `runtime_context`（source=manual）。
  - **模拟读取健康App**：可点“模拟读取健康App数据”预览一条 `data/virtual_health/` 记录；发送后 Agent 调 `get_health_app_data` 读取同一条（或自动随机）；回答显示“模拟健康App数据”及与数据集 Fitbit 的差异；
- 右栏：状态预测卡片（分数/80% 区间/置信度/完整度/因素/缺失/来源/生理数据来源）、今日计划时间线（任务/固定/用餐/休息/睡前准备、未排入、冲突、备选）、工具轨迹（参数/输出摘要/完整输出/重试次数）、日志/调试、模型与边界；
- 快捷问题：预测状态、排计划、天气、历史、事件、睡眠/当前累纠正、改到晚上、课取消；
- 多轮：同一会话内纠正/取消/改时段；页面“新会话”清空上下文；切换用户自动新会话并给出该用户建议日期；
- 所有回答与右侧面板来自同一个 `EnergyAgent.run()`；UI 不自行算分/算时间。

截图：`docs/ui_initial.png`、`docs/ui_plan.png`（另见 `docs/`）。

---

## 8. 项目结构

```text
our_agent/
  app.py                     # 统一网页入口（标准库 HTTP）
  config.yaml                # 日期/LLM/天气/排程配置
  requirements.txt
  README.md
  ASSUMPTIONS.md
  scripts/
    download_data.py         # GitHub/gh-proxy + LFS 处理
    build_dataset.py         # 清洗/特征/切分/审计
    train.py                 # 训练与评估
    make_plots.py            # 可选：报告图
    demo.py                  # 正常 + 边界 + 健康App案例，生成样例日志/演示稿
    check_llm.py             # 检查主机 API / DEEPSEEK_API_KEY 是否可用（不打印密钥）
    generate_virtual_health.py # 生成 data/virtual_health 模拟健康App数据
    run_all.ps1              # 全流程一键脚本（下载→构建→训练→评估→测试）
  src/
    config.py
    data/loaders.py          # 原始数据 → 规范表
    data/features.py         # 防泄漏特征（93 个）
    data/split.py            # 新用户 + 时间切分
    ml/linear.py             # 手写岭回归 + 求解器
    ml/tree.py               # 手写直方图树 + GBDT
    ml/preprocess.py         # 中位数填补/缺失指示/标准化
    ml/baselines.py          # 4 个基线
    ml/metrics.py            # 手写指标
    ml/trainer.py            # 训练/选择/测试/产物
    ml/inference.py          # 模型推理 + 区间/置信度/因素
    tools/registry.py        # Schema/白名单/校验/超时/重试/日志
    tools/runtime.py         # 工具装配
    tools/context.py         # get_context / get_health_history
    tools/weather.py         # get_weather（数据集/Open-Meteo/缓存）
    tools/events.py          # get_external_events
    tools/health_app.py      # get_health_app_data（模拟健康App读取）
    tools/model_tool.py      # predict_state（含 manual/health_app 覆盖）
    tools/planner.py         # estimate_task / plan_day
    tools/feedback.py        # save_feedback
    agent/agent.py           # Agent 循环/会话/降级
    agent/llm.py             # OpenAI-compatible + 主机 API 自动检测 + Mock 工厂
    agent/mock_llm.py        # 确定性 MockLLM（同一工具协议）
    agent/prompts.py         # 系统提示词
    agent/guardrails.py      # PII/注入/输出检查
    agent/logging.py         # JSONL 日志
    store/db.py              # SQLite
  eval/
    build_tasks.py           # 任务源
    test_tasks.jsonl         # 21 条任务（17 正式 + 4 注入）
    run_eval.py              # 评估入口（--llm auto|mock）
    real/                    # 真实主机 LLM 结果
    mock/                    # MockLLM 结果
  models/
    state_model.joblib / model_card.json / metrics.json
    predictions_test.csv / feature_importance.csv / seed_stability.csv
    plots/*.png              # 8 张图
    experiments/             # 实验报告/CSV/JSON/离线 dashboard/验证配置
    experiments_package.zip  # 实验包（报告+面板+artifacts+图+代码快照）
  data/
    raw/                     # ~1.35GB 原始数据（可重新下载；打包时可排除）
    processed/               # 规范观测表/特征表/切分/审计
    virtual_health/          # 模拟健康App数据（合成、不训练）
    weather_cache/           # 天气缓存
    agent.db                 # 会话/预测/反馈/计划
  logs/
    tool_calls.jsonl / events.jsonl
    sample_tool_calls.jsonl
    download_steps.log / build_dataset.log / train.log / eval.log / tests.log
  tests/test_core.py         # 31 项单元/集成测试
  docs/
    report_draft.md          # 报告草稿（≤15页目标）
    demo_video_script.md     # 3–5 分钟视频脚本
    team_contribution_template.md
    模型_工具_LLM_工作流说明.md # 面向读者的原理/工作流说明
    llm_check.txt            # 主机 API 检查（脱敏）
    demo_transcript.md       # 自动生成的演示对话记录
    ui_*.png
```

---

## 9. 测试与验收

```powershell
& $PY -m unittest discover -s tests -v
# Ran 31 tests ... OK
```

覆盖：PII/注入/输出检查；排程不重叠/冲突/超载/低状态/时段/估时优先级；目标日标签泄漏（改 D 标签特征不变）；手写模型学习能力；`predict_state` 分数/日志/固定 09:00/其他用户/睡眠 override；健康App读取/手动覆盖/冲突提示；白名单；重试（失败尝试 + 成功共 2 条日志）；Agent 注入拦截、排程分数一致、多轮反馈保留原预测、健康App/手动流程、天气单工具；评估任务文件满足 ≥10/≥5/≥3。

关键验收对照：

- [x] `python app.py` 可启动；`/api/chat` 走 `EnergyAgent.run()`；有有效主机 API 时自动用真实 LLM
- [x] `predict_state` 真实加载模型并返回三项预测；日志有调用
- [x] ≥2 工具（模型 + 天气/历史/事件 + 健康App）
- [x] 12 条多步正式任务；17 条正式；4 条注入；真实 LLM 与 MockLLM 各 21/21
- [x] 模型测试结果（按目标、基线/主模型）；Agent 测试结果（成功率/工具选择/延迟/失败/边界）
- [x] 注入/幻觉记录；失败/边界案例；健康App/手动生理数据流程
- [x] 日志字段齐全、脱敏、可追溯
- [x] 固定种子、运行脚本、依赖、数据下载脚本
- [x] 主机 `DEEPSEEK_API_KEY` 已检查（401 无效）；自动改用有效主机网关；密钥不打印/不提交
- [ ] 报告、视频、团队分工、zip 命名：见 `docs/` 草稿，需人工定稿

---

## 10. 已知缺口与改进方向

1. **睡眠质量仍弱于个人基线**：v2 用 85% GBDT + 15% 个人 14 日中位数混合，测试 ppMAE 0.560（v1 0.563），仍不如个人 7 日中位数 0.522；验证集上纯个人基线更强，但按作业要求不用纯基线替换模型，差距如实报告。
2. **冷启动改为全局中位数**：v2 冷启动 ppMAE 0.779/0.557/0.552（v1 0.928/0.660/0.716）；这是 population prior，不是个性化预测；新用户初期仍应降低依赖。
3. **known-user test 仅 14 人/452 行**：受数据覆盖影响；可补充“每参与者 70/15/15”作为第二评估视角。
4. **AWARE 屏幕/通话/活动识别未纳入**：文件大、时间有限；报告明确列为缺口。
5. **DEEPSEEK_API_KEY 无效（401）**：真实评估改用 DSH 主机网关 `DeepSeek-V4.1-Flash`；官方 DeepSeek 未测；密钥不打印/不提交。
6. **真实 LLM 评估规模小**：21 条任务（17 正式 + 4 注入）全过，但不能外推为通用能力；真实延迟均值约 15.1s、P95 约 62.5s（不同次运行有波动）；需要更大规模、独立作者任务集。
7. **MockLLM 100% 不代表真实能力**：Mock 仅用于无有效 Key 回退与单元测试；真实 LLM 结果见 `eval/real/`。
8. **健康App是模拟数据**：`data/virtual_health/` 为合成数据、不参与训练；真实健康软件接入需授权/隐私合规。
9. **报告/视频/分工**：按计划留给人工；已提供草稿/模板/截图/数据。
10. **UI 非 Streamlit**：环境无 Streamlit；标准库 UI 功能完整，但若课程强制 Streamlit，可替换 `app.py` 展示层，`EnergyAgent.run()` 不变。

---

## 11. 提交清单（待人工）

- 组队 2–3 人；一组一份；命名：`组号_项目名_成员1学号_成员1姓名_..._期末作业.zip`
- 代码仓库：README、数据说明（`data/processed/data_audit.md`）、模型权重（`models/`）、运行脚本、日志样例（`logs/sample_tool_calls.jsonl`）、测试任务清单（`eval/test_tasks.jsonl`）
- 项目报告：`docs/report_draft.md`（≤15 页，需补姓名/学号/分工并排版）
- 演示视频：`docs/demo_video_script.md`（3–5 分钟，正常 + 失败/边界 + 健康App）
- 测试集与结果：`eval/real/`、`eval/mock/`、`models/`
- 团队分工与贡献声明：`docs/team_contribution_template.md`
- 原理解释：`docs/模型_工具_LLM_工作流说明.md`（模型/工具/LLM/工作流术语与流程）
- 主机 API 检查记录：`docs/llm_check.txt`
- 复现：`requirements.txt`、`ASSUMPTIONS.md`、固定 seed 42、运行命令
- 打包建议：可排除 `data/raw/`（约 1.35GB，`download_data.py` 可重下）、`data/tmp/`、`data/agent.db`；保留 `data/processed/`、`data/virtual_health/`、`models/`、`logs/sample_tool_calls.jsonl`、`eval/`

---

## 12. 数据引用

Zhao, Chong; Cardei, Maria; Clark, Matthew; Yan, Runze; Doryab, Afsaneh. *Biobehavioral Rhythms in Everyday Life: Data and Models for Capturing Cyclic Behavior in Naturalistic Settings.* Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies (IMWUT), 2025. DOI: [10.1145/3770698](https://doi.org/10.1145/3770698). Dataset: <https://github.com/HAI-lab-UVA/Human-Rhythms-Dataset>.

本项目仅用于课程作业；状态预测是自评估计，不是医学诊断；不做因果结论。
