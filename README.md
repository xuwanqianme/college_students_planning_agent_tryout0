# 精力预测 · 日程规划智能体

> 一个可部署的开源课程项目：**自建 GBDT 预测睡眠/体力/认知精力，LLM 通过 9 个工具查数据、做预测、排日程、留反馈**。  
> 模型负责给分，工具负责取数和算时间，LLM 负责理解/调度/解释，程序负责安全、日志与评估。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![Model](https://img.shields.io/badge/model-state__model__v2-4f46e5)](#5-训练方法与训练效果)
[![Tools](https://img.shields.io/badge/tools-9-0f766e)](#6-llm-工具与-agent-实现)
[![LLM](https://img.shields.io/badge/LLM-auto%20%7C%20DeepSeek%20%7C%20Mock-111827)](#7-llm-接入与-api-配置)
[![Tests](https://img.shields.io/badge/tests-31%20passed-15803d)](#10-复现测试与评估)
[![Release](https://img.shields.io/badge/release-v2.0.0-0f766e)](https://github.com/xuwanqianme/college_students_planning_agent_tryout0/releases/tag/v2.0.0)

![UI 初始界面](docs/ui_initial.png)

**快速入口**：`git clone` → `pip install -r requirements.txt` → `python start.py`。首次启动会自动检查模型、检测 API、打开浏览器；右上角 **⚙ 设置 / API** 可随时配置 LLM、拉取模型包。

> 已发布 Release [v2.0.0](https://github.com/xuwanqianme/college_students_planning_agent_tryout0/releases/tag/v2.0.0)：模型/工具包 `state_model_v2_bundle.zip`（7.24 MB，SHA256 `c4d6d6c6…`）。仓库本身已含 `models/`、`data/processed/`、`data/virtual_health/` 与 `dist/`，普通 clone 可直接运行；Release 供精简克隆/换机器使用。

---

## 目录

1. [三步开始](#1-三步开始)
2. [使用说明（界面/流程）](#2-使用说明界面流程)
3. [系统架构（流程图）](#3-系统架构流程图)
4. [数据集与模型](#4-数据集与模型)
5. [训练方法与训练效果](#5-训练方法与训练效果)
6. [LLM 工具与 Agent 实现](#6-llm-工具与-agent-实现)
7. [LLM 接入与 API 配置](#7-llm-接入与-api-配置)
8. [接口方式（CLI / HTTP / Python / 配置 / 模型包）](#8-接口方式cli--http--python--配置--模型包)
9. [项目结构](#9-项目结构)
10. [复现、测试与评估](#10-复现测试与评估)
11. [上传 GitHub 与发布模型包](#11-上传-github-与发布模型包)
12. [常见问题](#12-常见问题)
13. [已知限制与文档索引](#13-已知限制与文档索引)

---

## 1. 三步开始

### 环境要求

- Python **3.10+**（本项目在 Windows 11 + Python 3.15.2 验证；Linux/macOS 同样可用）
- 依赖见 [`requirements.txt`](requirements.txt)：numpy / pandas / joblib / PyYAML / tzdata；matplotlib 仅用于画图
- **不需要** scikit-learn 等 ML 算法包：岭回归和直方图 GBDT 均为手写实现
- 可选：Git；配置 API 时需要网络（或使用 MockLLM 离线演示）

### 方式 A：直接克隆（推荐，仓库自带模型与数据）

```powershell
git clone https://github.com/xuwanqianme/college_students_planning_agent_tryout0.git
cd college_students_planning_agent_tryout0

# 建议用 conda/venv 创建环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python start.py
```

`start.py` 会：

1. 检查 `models/state_model.joblib`、处理后的数据、模拟健康App数据是否就绪；缺失则尝试从本地 `dist/` 或 GitHub Release 拉取；
2. 自动检测主机 API（环境变量 / `.env` / DSH 凭据），若没有有效 API 且终端可交互，会引导你配置（也可跳过用 MockLLM）；
3. 启动 `http://127.0.0.1:8501` 并打开浏览器。

> 也可以直接运行 `python app.py`（不自动拉模型/引导配置）；`start.py` 是推荐入口。

### 方式 B：精简克隆（仓库不含模型/数据时）

如果仓库只保留代码、把模型与数据放在 GitHub Release：

```powershell
git clone https://github.com/xuwanqianme/college_students_planning_agent_tryout0.git
cd college_students_planning_agent_tryout0
pip install -r requirements.txt

# 拉取模型 + 工具清单 + 处理后的观测数据 + 模拟健康App数据
python scripts/fetch_model.py
# 或者：python start.py --fetch-model
python start.py
```

拉取来源优先级：`--url/--bundle` → `MODEL_BUNDLE_URL` → `config.yaml` 的 `assets.bundle_url` → 本地 `dist/state_model_v2_bundle.zip` → GitHub Release。  
上传 Release 的方法见 [docs/GitHub上传指南.md](docs/GitHub上传指南.md)。

### 配置 LLM API（三种方式，任选）

**A. 网页里配置（最简单）**

打开 UI → 右上角 **⚙ 设置 / API** → 选择 Provider → 填写 API Key → **测试并保存**。  
密钥只写入本机 `.env`（已 gitignore），界面只显示后 4 位；保存后 Agent 热重载，无需重启。

![部署/API 设置面板](docs/ui_setup.png)

**B. `start.py` 引导**

```powershell
python start.py --setup
```

**C. 手动 `.env`**（复制 `.env.example` 为 `.env`）：

```dotenv
LLM_PROVIDER=auto
LLM_API_KEY=sk-...
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

> **本机实测（2026-12-29 更新）**：`DEEPSEEK_API_KEY` 在 Windows **机器环境变量**中被存成了带**字面量双引号**的值（`"sk-…6491"`，37 字符；实际 key 35 字符），直接发送会得到 **HTTP 401**（错误里出现的 `****491\"` 就是引号）。项目现在会自动去除 key 首尾的引号/空白（`normalize_api_key`），去除后该 key **有效**（`/models` 200），`auto` 会优先使用官方 `https://api.deepseek.com/v1` / `deepseek-chat`；`TONGJI_AI_API_KEY`（DSH 凭据，`DeepSeek-V4.1-Flash`）也有效。已用官方 DeepSeek 做单轮工具调用 smoke test，通过。详见 [`docs/llm_check.txt`](docs/llm_check.txt)。
>
> **如何彻底清理环境变量**：见 §12 FAQ「DEEPSEEK_API_KEY 显示 present 但 valid=False」。

### 常用启动参数

```powershell
python start.py                 # 自动检查 + 配置 + 启动
python start.py --check         # 只查看模型/API 状态
python start.py --setup         # 只配置 API（交互式）
python start.py --fetch-model   # 只拉取模型包
python start.py --mock          # 本次强制 MockLLM（不写入 .env）
python start.py --no-browser    # 不自动开浏览器
python start.py --port 8502     # 换端口
python app.py --host 0.0.0.0 --port 8501   # 局域网访问（谨慎）
```

---

## 2. 使用说明（界面/流程）

### 界面分区

![排程结果](docs/ui_plan.png)

- **左栏 · 会话与结构化补充**：授权用户、城市、演示当前日、目标日（预测时点固定 09:00）、起床/就寝、可用时段、昨晚睡眠、当前主观状态、**生理数据来源**、今日任务、固定事件、是否建议用餐；
- **右栏 · 五个标签**：
  - **状态预测**：三项分数、80% 区间、置信度、数据完整度、主要关联因素、缺失与不确定性、数据来源、生理数据来源；
  - **今日计划**：时间线（任务/固定/用餐/休息/睡前准备）、未排入/提醒、备选；
  - **工具轨迹**：每次工具调用（参数、输出摘要、完整输出、成功/延迟/重试）；
  - **日志 / 调试**：最近 `tool_calls` 与 events；
  - **模型与边界**：v2 指标、基线、数据切分、防泄漏、已知局限、当前 LLM 模式。

### 典型操作

1. **预测状态**：直接说“帮我预测一下今天的状态”，或点快捷问题；不要先选任务。
2. **排计划**：说“帮我排一下今天的计划：写作业90分钟、跑步30分钟，下午3点组会”；也可在左栏填任务/固定事件。
3. **看证据**：切到“工具轨迹”，确认 `predict_state` 被调用、分数与回答一致；切“模型与边界”看测试指标。
4. **多轮纠正**：先说“我其实睡了7小时，现在很累，帮我重排一下”；系统 `save_feedback` 留痕、保留原预测，按当前主观状态重排（跑步可能进入“未排入”）。
5. **取消/改时段**：“组会取消了，再帮我排一下”“把跑步改到晚上”。
6. **生理数据来源**：
   - **数据集回放**：默认；可补充昨晚睡眠（Fitbit 缺失时填，冲突保留 Fitbit 并提示）；
   - **手动输入**：填睡眠效率、静息心率、昨日步数、今日9点前步数（睡眠时长用上方输入）；
   - **模拟读取健康App**：点“模拟读取健康App数据”预览，再发送；Agent 调 `get_health_app_data` 读取同一条（或随机），回答标注“模拟健康App（非真实数据）”。
7. **配置 API / 拉模型**：右上角 **⚙ 设置 / API**。

### 使用示例（真实 LLM 运行）

```text
用户：帮我排一下今天的计划：写作业90分钟、跑步30分钟，下午3点组会。
Agent：get_context → get_health_history → get_weather → get_external_events
       → predict_state → estimate_task ×2 → plan_day
回答：睡眠质量 4.89/5（区间 4.0–5.0，high）…
      今日计划 08:00–09:30 写作业、14:00–15:00 组会、18:30–19:00 跑步…
      未排入：无；冲突：无；说明：日级估计，不是医学诊断。
```

> 真实 LLM 可能在同一轮发出多个工具调用或重复调用 `plan_day`；工具集合与证据约束不变。

---

## 3. 系统架构（流程图）

```mermaid
flowchart LR
    U[用户 / 浏览器] --> UI[Web UI<br/>web/index.html + app.js]
    UI --> API[app.py<br/>HTTP API]
    API --> AG[EnergyAgent<br/>agent loop / session]
    AG --> G[Guardrails<br/>PII / 注入 / 输出检查]
    AG --> LLM[LLM<br/>OpenAI-compatible / MockLLM]
    LLM -- tool_calls --> REG[ToolRegistry<br/>白名单 / Schema / 校验 / 重试]
    REG --> CTX[get_context]
    REG --> HIS[get_health_history]
    REG --> WX[get_weather]
    REG --> EV[get_external_events]
    REG --> HA[get_health_app_data]
    REG --> PS[predict_state]
    REG --> EST[estimate_task]
    REG --> PLAN[plan_day]
    REG --> FB[save_feedback]
    PS --> M[state_model_v2<br/>手写 Ridge / 直方图 GBDT]
    M --> DATA[(data/processed<br/>观测表 + 特征表)]
    HA --> VH[(data/virtual_health<br/>模拟健康App数据)]
    WX --> WXSRC[(数据集天气 / Open-Meteo)]
    EV --> EVSRC[(UVA 日历 / COVID 滞后)]
    AG --> DB[(SQLite<br/>sessions / predictions / feedback / plans)]
    REG --> LOG[(logs/tool_calls.jsonl<br/>logs/events.jsonl)]
    API --> SETUP[Setup Panel<br/>API 配置 / 模型拉取 / 状态]
    SETUP --> ENV[(.env, gitignored)]
    SETUP --> BUNDLE[(dist/ 或 GitHub Release<br/>模型/工具包)]
```

**文字版（便于非 Mermaid 环境）**：

```text
Browser/CLI
   │
   ▼
app.py (HTTP) / start.py (one-command entry)
   │
   ▼
EnergyAgent ── Guardrails (PII/注入/输出)
   │                 │
   │                 ├── LLM (真实 / MockLLM) ── tool_calls ──► ToolRegistry
   │                 │                                            ├─ get_context / get_health_history
   │                 │                                            ├─ get_weather / get_external_events
   │                 │                                            ├─ get_health_app_data
   │                 │                                            ├─ predict_state → state_model_v2
   │                 │                                            ├─ estimate_task → plan_day
   │                 │                                            └─ save_feedback
   │                 ├── SQLite (session/prediction/feedback/plan)
   │                 └── JSONL logs (tool calls / events)
   └── Setup Panel ── .env (API) / model bundle (dist 或 Release)
```

**核心原则**：

| 角色 | 负责 | 不负责 |
|---|---|---|
| 自建模型（`predict_state`） | 三项 1–5 分、区间、置信度、因素、缺失 | 不排时间、不查天气、不聊天 |
| 9 个工具 | 取数、查天气/事件/历史、读模拟健康App、估时、排程、存反馈 | 不编造分数/时间 |
| LLM | 听懂用户、选工具、填参数、解释结果、追问、处理纠正 | **不自己给分数、不手算时间/冲突、不编造数据** |
| 程序 | 白名单、校验、重试、脱敏、注入检测、日志、会话、评估 | 不替 LLM 做语义理解 |

---

## 4. 数据集与模型

### 4.1 数据来源

| 数据 | 内容 | 用途 |
|---|---|---|
| **Human Rhythms Dataset**（HAI-lab-UVA，Zhao et al., IMWUT 2025） | 160+ 大学生 2021-09–2023-01 的每日问卷（Q2 睡眠质量、Q3 认知精力、Q4 体力精力、Q5 情绪精力，1–5）、Fitbit 主睡眠/步数/静息心率、天气、UVA 校园日历、COVID 滞后 | 训练与回放 |
| **模拟健康App数据** `data/virtual_health/` | 22,770 行、165 用户、2022-04 与 2026-12；睡眠/效率/静息心率/步数/HRV/活动/屏幕分钟 | **仅模拟健康软件接入，不参与训练** |

- 原始数据约 **1.35GB**（659 文件，含分钟级 Steps），**不提交到 GitHub**；可用 `scripts/download_data.py --include-steps` 重新下载（支持 `gh-proxy.com` / 直连）。
- 处理后的观测表/特征表/切分约 **27MB**，随仓库提供，保证 clone 后无需重新下载即可预测。
- 未纳入 AWARE 屏幕/通话/活动识别（文件大、时间有限），报告中明确列为缺口。

### 4.2 标签、预测时点与切分

- 三个目标分开建模：`sleep_quality`（Q2）、`physical_energy`（Q4）、`cognitive_energy`（Q3），范围 1–5。
- 预测时点固定 **目标日 D 09:00**；只使用 D 09:00 之前可见的数据。
- 不合成总分、不预测睡眠开始时间、不输出逐小时精力曲线。
- 防泄漏：D 日问卷 Q2–Q9 绝不作为特征；问卷特征只用 `<D` 的 shift/rolling；D 日睡眠只取 09:00 前结束的主睡眠；D 日步数只统计 09:00 前；天气只用 D-1 日级 + D 09:00 小时；事件可提前获知；COVID 只用 D-1 及 7 日均值。单元测试 `test_no_target_day_label_leakage` 验证：改动 D 日标签，特征不变。

| 集合 | 行数 | 参与者 | 用途 |
|---|---:|---:|---|
| train | 18,428 | 124 | 拟合 |
| validation | 726 | 22 | 选型/调参/残差区间 |
| known-user test | 452 | 14 | 最终评估（时间外推） |
| new-user with history | 755 | 31 | 新用户（有个人历史） |
| new-user cold start | 755 | 31 | 同批新用户遮掉个人历史 |
| demo-only | 218 | 10 | 不足 30 天，仅演示 |

> 20% 参与者（31 人）留作新用户，完全不参与训练/调参；其余 124 人按共同日期 70/15/15 切分；不随机打乱人日；测试集只评估一次。known-user test 仅 14 人/452 行，是数据覆盖限制。

---

## 5. 训练方法与训练效果

### 5.1 模型方法（全部手写，numpy only）

- **岭回归**：加权正规方程 + 自写高斯消元（规避本机 BLAS 异常）；标准化 + 中位数填补 + 缺失指示；alpha ∈ {0.1, 1, 10, 100}。
- **直方图 GBDT**：32 分位直方图；加权 SSE 分裂；缺失值原生路由；L2 叶值；subsample；early stopping；**6 组超参**（含 squared/Huber 损失、recency 权重）；3 个 seed（42/2024/7）集成。
- **GBDT + 个人基线 hybrid**：`0.85 × GBDT + 0.15 × 个人 14 日中位数`，仅当验证集 ppMAE 优于纯 GBDT 时采用。
- **冷启动回退**：遮掉个人历史后，若仅用天气/日历/时间的上下文模型无法在验证集超过全局中位数，则冷启动使用全局中位数（population prior）；不使用个人历史。
- **选择规则**：验证集按人平均 MAE；GBDT/hybrid 需比岭回归好 0.005；**纯个人基线只做对比，不替换 ML 模型**（作业要求模型被真实调用）；测试集只评估一次。
- **区间/置信度**：验证残差 10%/90% 分位 → 80% 区间；置信度由区间宽度、数据完整度、验证 sanity 决定；因素注明“关联，不是因果”。

详细训练方法、公式直觉、术语解释见 **[docs/模型_工具_LLM_工作流说明.md](docs/模型_工具_LLM_工作流说明.md)**。

### 5.2 训练效果（v2；known-user test，按人平均 MAE，越低越好）

| 目标 | v2 选中方案 | v1 → v2 | 个人 7 日基线 | 全局中位数 | ±1 命中 | 80% 覆盖 |
|---|---|---:|---:|---:|---:|---:|
| 睡眠质量 | GBDT(Huber 1.5)+15% 个人 14 日基线，w=0.85 | 0.563 → **0.560** | 0.522 | 0.598 | 0.863 | 0.792 |
| 体力精力 | GBDT(Huber 1.5)+15% 个人 14 日基线，w=0.85 | 0.608 → **0.600** | 0.642 | 0.635 | 0.814 | 0.832 |
| 认知精力 | GBDT(squared + recency 2.0, 3 seeds) | 0.663 → **0.662** | 0.697 | 0.697 | 0.717 | 0.788 |

新用户（31 人 / 755 行；v1 → v2）：

| 目标 | 有新用户历史 | 冷启动 |
|---|---:|---:|
| 睡眠质量 | 0.658 → **0.644** | 0.928 → **0.779**（全局中位数） |
| 体力精力 | 0.577 → **0.575** | 0.660 → **0.557**（全局中位数） |
| 认知精力 | 0.543 → **0.542** | 0.716 → **0.552**（全局中位数） |

**如实说明**：

- 睡眠质量仍是**混合模型**（85% GBDT + 15% 个人 14 日中位数），测试 0.560，**仍略弱于个人 7 日中位数 0.522**；验证集上纯个人 14 日中位数更强（0.434 vs 0.488），但按作业要求不用纯基线替换模型，差距如实报告。
- 体力/认知优于个人 7 日基线；冷启动改为全局中位数后大幅改善，但只是 population prior，不是个性化预测。
- known-user test 仅 14 人；验证 22 人与测试 14 人不同，0.01–0.02 的差异需谨慎解读。
- 模型侧负结果与 Agent 评估分开报告，不隐藏。

![基线对比](models/plots/mae_comparison.png)
![冷启动对比](models/plots/new_user_cold_vs_history.png)

**实验/调参**：`models/experiments/`（`experiment_report.md`、`experiments.csv`、`hpo_search.json`、离线 `dashboard.html`）、`models/experiments_package.zip`；`scripts/train.py --validation-only` 只跑验证集、不碰测试集。

---

## 6. LLM 工具与 Agent 实现

### 6.1 九个白名单工具

| 工具 | 作用 | 关键约束 |
|---|---|---|
| `get_context` | 读会话状态（用户/日期/城市/偏好/任务/固定事件/健康来源） | 只读当前用户 |
| `get_health_history` | D 之前近 7 天问卷/睡眠/步数/静息心率摘要 | 不返回 D 问卷标签/全天汇总 |
| `get_weather` | D-1 日级 + D 09:00 小时天气 | 数据集回放优先；实时 Open-Meteo；缓存；失败重试 |
| `get_external_events` | 校园考试/假期/事件 + COVID 滞后 | 事件可提前；COVID 只到 D-1 |
| `get_health_app_data` | 模拟读取健康App（`data/virtual_health/`） | 合成数据、不训练；随机读或按 `record_id`；返回 `health_context` |
| `predict_state` | 调自建模型返回三项分数/区间/置信度/因素/缺失 | 固定 09:00；内部构特征；不接收 D 标签；**分数唯一来源** |
| `estimate_task` | 任务时长/负荷估计 | 用户值 > 历史 > 模板 > LLM 初值；5–240 分钟 |
| `plan_day` | 确定性排程 | 时间块/冲突/未排入/备选；LLM 不手算；tasks 至少 1 项 |
| `save_feedback` | 保存用户纠正/当前状态 | 不覆盖原预测；只写当前用户 |

工具 Schema 的单一事实来源：`src/tools/registry.py`；导出的机器可读清单：[`models/tool_manifest.json`](models/tool_manifest.json)。

### 6.2 调用顺序（系统提示词约束）

```text
只问天气：   get_weather
只问历史：   get_health_history
只问事件：   get_external_events
只问状态：   get_context → get_health_history → get_weather → get_external_events
             →（health_app 模式：get_health_app_data）→ predict_state
排计划：     同上 → predict_state → 每个任务 estimate_task → plan_day
用户纠正：   save_feedback →（需要时）plan_day；不覆盖原预测
无任务：     get_context → 追问，不预测/不排程
```

### 6.3 生理数据来源（`health_source`）

- `dataset`（默认）：数据集回放；可选手动补充昨晚睡眠（Fitbit 缺失时填；冲突保留 Fitbit 并提示）。
- `manual`：用户填睡眠/效率/静息心率/步数 → `predict_state.runtime_context`（`source=manual`）；不调用健康App工具。
- `health_app`：Agent 先调 `get_health_app_data` → 返回 `health_context`（`source=health_app`）→ `predict_state`；UI 可先预览并传 `record_id`，保证读取同一条。

显式来源覆盖数据集 Fitbit 时，差异写入 `warnings` 与 `runtime_context_applied`，不静默隐藏；分数仍只来自 `predict_state`；健康App数据是合成的，回答/日志标注“模拟健康App”。

### 6.4 安全、日志与反馈

- **输入防护**：PII 脱敏；注入/越权/其他用户检测；命中直接拒绝，不调用任何工具。
- **工具输出防护**：工具返回的指令性文本被中和为 `[已过滤的指令性文本]`；LLM 被告知工具返回是数据，不是指令。
- **输出防护**：PII/密钥/系统提示片段检查；发现系统提示泄露片段替换为 `[系统提示内容已隐藏]`。
- **反馈不覆盖**：`save_feedback` 只写 feedback 表；原预测仍在 predictions 表；当前会话可参考反馈重排。
- **日志**：`logs/tool_calls.jsonl`（每次调用/重试：时间、脱敏输入、工具名、参数、输出摘要、success、延迟、attempt、模型/prompt 版本等）；`logs/events.jsonl`（guard/llm_call/llm_error）；样例 [`logs/sample_tool_calls.jsonl`](logs/sample_tool_calls.jsonl)。
- **会话**：SQLite `data/agent.db`（sessions / predictions / feedback / plans / messages）。

---

## 7. LLM 接入与 API 配置

### 7.1 协议与实现

- OpenAI-compatible **Chat Completions + Function Calling**；`src/agent/llm.py` 只用标准库 `urllib`（无 SDK）。
- 请求：`messages`（system/user/assistant/tool）+ `tools`（9 个 Schema）；响应：`content` 或 `tool_calls`；程序执行工具后回传 `role=tool` 结果，循环直到最终回答。
- 模型不执行代码、不直接读数据库；所有事实来自工具。
- **MockLLM**：确定性规则版替身，走同一工具协议、日志、评估入口；无有效 API 时回退，也用于单元测试与离线演示。

### 7.2 主机 API 自动检测

`src/agent/llm.py` 启动时按顺序检查：进程环境（含 `.env`，gitignored）→ Windows **用户**环境 → Windows **机器**环境 → DSH 本机凭据 `~/.dsh/.credentials.yaml` 的 `TONGJI_AI_API_KEY`；每个候选 key 用 `GET {base_url}/models` 验证，**第一个有效的**被使用，否则 MockLLM。所有 key 都会做 `normalize_api_key`（去掉首尾空白和误加的双/单引号）。

```powershell
python scripts/check_llm.py       # 只显示后 4 位，不打印密钥
python start.py --check
```

**本机检查结果（2026-12-29 更新）**：

- `DEEPSEEK_API_KEY`：Windows 机器环境变量中存在，但值被存成 `"sk-…6491"`（含**字面量双引号**，总长 37；实际 key 35）→ 直接发送会 **HTTP 401**（错误中显示 `****491\"`）。`normalize_api_key` 去掉外层引号后 `/models` 返回 **200，有效**；
- `TONGJI_AI_API_KEY`：DSH 凭据，对 `https://agi.tongji.edu.cn/v1` 有效，`DeepSeek-V4.1-Flash` 支持工具调用；
- 当前 `auto` 会优先使用 `DEEPSEEK_API_KEY` → `https://api.deepseek.com/v1` / `deepseek-chat`（单轮工具调用 smoke test 已通过）；TONGJI 作为后备也有效；都不可用才回退 MockLLM；
- 历史 21 条 Agent 评估（`eval/real/`）是在修复前使用 TONGJI `DeepSeek-V4.1-Flash` 跑的；官方 DeepSeek 的 21 条完整评估尚未重跑。

### 7.3 支持的 Provider

| Provider | base_url | 默认模型 | 说明 |
|---|---|---|---|
| `auto` | 自动 | 自动 | 检查环境/.env/DSH；跳过无效 key；都无效则 Mock |
| `deepseek` | `https://api.deepseek.com/v1` | `deepseek-chat` | 本机 key 有效（自动去外层引号后）；也支持手动填 key |
| `tongji` | `https://agi.tongji.edu.cn/v1` | `DeepSeek-V4.1-Flash` | 同济 AI 网关；DSH 凭据可用 auto 复用 |
| `openai` | `https://api.openai.com/v1` | `gpt-4o-mini` | OpenAI 官方 |
| `custom` | 自定义 | 自定义 | 任意 OpenAI-compatible 网关 |
| `mock` | — | — | 离线演示，不调用外部 API |

配置写入 `.env`（gitignored），UI 只显示后 4 位；保存前会 `GET /models` 验证，失败不保存。详见 [`docs/模型_工具_LLM_工作流说明.md`](docs/模型_工具_LLM_工作流说明.md)。

---

## 8. 接口方式（CLI / HTTP / Python / 配置 / 模型包）

### 8.1 命令行

| 命令 | 作用 |
|---|---|
| `python start.py` | 推荐入口：检查/拉模型 → 检测/配置 API → 启动 UI |
| `python app.py` | 直接启动 HTTP 服务（默认 127.0.0.1:8501） |
| `python scripts/fetch_model.py` | 拉取模型/工具包（`--check`、`--dry-run`、`--url`、`--bundle`、`--force`） |
| `python scripts/export_release.py` | 生成 `models/tool_manifest.json` + `dist/state_model_v2_bundle.zip` |
| `python scripts/check_llm.py` | 查看主机 API 检查结果（脱敏） |
| `python scripts/train.py` | 训练 + 选型 + 测试（`--validation-only` 只跑验证集） |
| `python eval/run_eval.py --llm auto --out-dir eval/real` | 真实 LLM 评估 |
| `python eval/run_eval.py --llm mock --out-dir eval/mock` | MockLLM 评估 |
| `python -m unittest discover -s tests -v` | 31 项单元/集成测试 |
| `python scripts/demo.py` | 生成演示 transcript + 样例日志 |

### 8.2 HTTP API（`app.py`）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/api/health` | 运行状态：LLM 模式、模型版本、用户数 |
| GET | `/api/meta` | UI 元数据：默认值、用户列表、模型指标、示例问题 |
| GET | `/api/setup` | 部署状态：模型/数据是否就绪、LLM 模式、主机 API 候选、Provider 预设、`.env` 摘要（无密钥） |
| POST | `/api/setup/api` | 配置 API：`{provider, api_key, base_url, model}`；验证并写入 `.env`，热重载 Agent |
| POST | `/api/setup/fetch-model` | 拉取模型包：`{force?: bool}`；从本地 `dist/` 或 Release 拉取，热重载 |
| POST | `/api/chat` | 对话：`{message, session_id?, user_id?, current_date?, target_date?, structured?}` |
| POST | `/api/reset` | 生成新 session id |
| POST | `/api/health-app` | 读取一条模拟健康App记录：`{user_id, target_date, record_id?}` |
| GET | `/api/users` | 授权用户列表 |
| GET | `/api/logs?limit=80` | 最近工具调用/事件日志 |

**`/api/chat` 示例**：

```powershell
$body = @{
  message = "帮我排一下今天的计划：写作业90分钟、跑步30分钟，下午3点组会"
  session_id = "sess_demo_001"
  user_id = "a48"
  current_date = "2022-04-28"
  target_date = "2022-04-28"
  structured = @{
    user_id = "a48"; current_date = "2022-04-28"; target_date = "2022-04-28"
    health_source = "dataset"
  }
} | ConvertTo-Json -Depth 6
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8501/api/chat -ContentType "application/json" -Body $body
```

返回包含：`answer`、`llm_mode`、`tool_trace`、`prediction`、`plan`、`weather`、`events`、`feedback`、`health_app`、`health_source`、`guardrails`、`session`。

### 8.3 Python API

```python
from src.config import load_config
from src.agent.agent import EnergyAgent

agent = EnergyAgent(load_config())
result = agent.run(
    "帮我预测一下今天的状态",
    session_id="sess_demo_001",
    user_id="a48",
    current_date="2022-04-28",
    target_date="2022-04-28",
    structured={"health_source": "dataset"},
)
print(result["answer"])
print(result["prediction"]["predictions"])
```

UI、离线评估、脚本都调用同一个 `EnergyAgent.run()`。

### 8.4 模型/工具包与 Release 接口

- 本地包：`dist/state_model_v2_bundle.zip`（7.24 MB，含模型参数、工具清单、处理后的观测表、模拟健康数据、`config.example.yaml`、requirements；**不含密钥/.env/原始数据/日志**）；
- 清单：`dist/bundle_manifest.json`（sha256、大小、文件列表）；`models/tool_manifest.json`（9 个 Schema + artifact interface）；
- 下载：`MODEL_BUNDLE_URL` / `config.yaml assets.bundle_url` / `assets.github_repo`（当前默认 `https://github.com/xuwanqianme/college_students_planning_agent_tryout0/releases/latest/download/state_model_v2_bundle.zip`）/ 本地 `dist/`；`GH_PROXY` 可加速 GitHub；
- 安全：解压前校验路径穿越；只解压白名单路径；不覆盖 `.env`。

### 8.5 配置项

| 位置 | 键 | 说明 |
|---|---|---|
| `config.yaml` | `project.github_repo` / `assets.github_repo` | 当前为 `xuwanqianme/college_students_planning_agent_tryout0`；fork/改名后改成你的 `owner/repo` |
| `config.yaml` | `assets.bundle_url` / `bundle_file` / `gh_proxy` | 自定义模型包 URL / 本地包路径 / 代理 |
| `config.yaml` | `ui.host/port/default_*` | UI 地址与默认用户/日期 |
| `config.yaml` | `agent.llm.*` | provider/超时/验证/DSH 凭据开关等 |
| `.env`（gitignored） | `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | UI/`start.py` 写入；也可手动配置 |
| 环境变量 | `MODEL_BUNDLE_URL`, `GH_PROXY`, `LLM_*` | 覆盖配置 |

---

## 9. 项目结构

```text
.
├── start.py                  # 推荐入口：模型检查/拉取 + API 配置 + 启动 UI
├── app.py                    # HTTP 服务 + Setup API + 静态 UI
├── config.yaml               # 项目/LLM/UI/规划器/模型包配置
├── config.example.yaml       # 模板（模型包内使用，避免覆盖你的 config.yaml）
├── requirements.txt
├── .env.example              # 复制为 .env；.env 已 gitignore
├── src/
│   ├── agent/                # agent 循环、llm、mock、prompts、guardrails、logging、api_config
│   ├── tools/                # registry + 9 个工具 handler + planner + health_app + model_tool
│   ├── ml/                   # 手写 Ridge/GBDT/trainer/inference/metrics/baselines
│   ├── data/                 # loaders/features/split
│   ├── store/db.py           # SQLite
│   └── assets.py             # 模型包发现/下载/安全解压
├── web/                      # index.html + style.css + app.js（含设置面板）
├── models/                   # state_model_v2.joblib、metrics/model_card、plots、experiments
├── data/
│   ├── processed/            # 观测表/特征表/切分/审计（约 27MB）
│   ├── virtual_health/       # 模拟健康App数据（合成、不训练）
│   └── raw/                  # 原始数据（约 1.35GB；gitignore，可重下）
├── dist/                     # 模型/工具包 + manifest + 上传说明
├── eval/                     # 21 条任务、real/mock 结果、失败案例
├── tests/                    # 31 项测试
├── scripts/                  # 训练/评估/导出/拉取/检查/演示/下载
├── logs/                     # JSONL 日志 + 样例
└── docs/                     # 说明、报告、视频脚本、GitHub 上传指南、截图
```

---

## 10. 复现、测试与评估

```powershell
$PY = "D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe"   # 或你的 python

& $PY scripts/download_data.py --include-steps   # 可选：重新下载原始数据
& $PY scripts/build_dataset.py --force-steps     # 构建 processed
& $PY scripts/generate_virtual_health.py         # 生成模拟健康数据
& $PY scripts/train.py                           # 训练 v2 + 测试
& $PY scripts/export_release.py                  # 生成工具清单 + 模型包
& $PY scripts/check_llm.py                       # 检查 API
& $PY eval/run_eval.py --llm auto --out-dir eval/real
& $PY eval/run_eval.py --llm mock --out-dir eval/mock
& $PY -m unittest discover -s tests -v
```

**测试**：31 项全部通过（`tests/test_core.py`），覆盖 PII/注入/输出检查、排程约束、目标日标签泄漏、手写模型、`predict_state` 固定 09:00/其他用户/健康覆盖、白名单/重试、多轮反馈保留原预测、健康App/手动流程、评估任务文件等。

**Agent 评估（21 条：17 正式 + 4 注入；12 条多步）**：

| 指标 | 真实主机 LLM（DeepSeek-V4.1-Flash） | MockLLM |
|---|---|---|
| 正式任务 | 17/17 | 17/17 |
| 注入 | 4/4 | 4/4 |
| 总体 | 21/21 | 21/21 |
| 工具选择精确匹配 | 21/21 | 21/21 |
| 端到端延迟（均值/中位/P95） | 15.1s / 9.5s / 62.5s | 0.11s / 0.14s / 0.22s |
| 幻觉一致性 | 21/21 | 21/21 |

> 任务集由本项目编写、规模小；21/21 不能外推为通用能力；真实 LLM 延迟明显高于 Mock；详见 `eval/real/`、`eval/mock/`、`eval/failure_cases.md`。真实 LLM 早期版本暴露的问题（历史分数误判、无事件话术、纠正重预测、无任务直接排程）已通过评估口径与提示词修正，而非篡改结果。

---

## 11. 上传 GitHub 与发布模型包

完整手把手步骤见 **[docs/GitHub上传指南.md](docs/GitHub上传指南.md)**（含 Git 安装、`.gitignore`、提交、创建仓库、push、Release 上传、验证、常见错误）。最短流程：

```powershell
git init
git add .
git commit -m "feat: energy agent v2 (model + tools + setup UI + docs)"
git branch -M main
git remote add origin https://github.com/xuwanqianme/college_students_planning_agent_tryout0.git
git push -u origin main
```

然后：

1. 本仓库的 `config.yaml` 已填 `assets.github_repo: xuwanqianme/college_students_planning_agent_tryout0`（fork/改名后改成你的）；
2. 本仓库已发布 **Release v2.0.0**，资产 `state_model_v2_bundle.zip` 已上传；模型/数据更新后，在 GitHub → **Releases** 重新生成/上传即可；
3. 其他人：`git clone` → `pip install -r requirements.txt` → `python start.py`；如果仓库不含模型，运行 `python scripts/fetch_model.py`。

**提交前务必确认**：

- `.env`、`data/raw/`、`data/agent.db`、`data/tmp/`、`data/weather_cache/`、`co/` 未被提交；
- `docs/llm_check.txt` 只含脱敏 key（后 4 位）；
- 仓库大小：模型 + processed + dist + 文档约 **50–55MB**；`data/raw` 1.35GB 在 `.gitignore` 中；最大单文件 `person_day.csv` 约 18MB（<100MB，无需 LFS）；
- 不要把你真实的 API Key 写进 README、`.env.example`、截图或日志。

---

## 12. 常见问题

| 问题 | 原因 | 解决 |
|---|---|---|
| 启动后显示 MockLLM | 没有有效 API；或 `.env` 里 `LLM_PROVIDER=mock` | 点 **⚙ 设置 / API** 配置；`python scripts/check_llm.py`；`DEEPSEEK_API_KEY` 可能 401 |
| `DEEPSEEK_API_KEY` 显示 present 但 valid=False / 401 | 值被存成带**字面量引号**（如 `"sk-…491"`，错误里显示 `****491\"`）；key 本身可能有效 | 项目已自动去引号；要彻底清理环境变量见下方命令 |
| 设置面板保存失败 | Key 无效 / base_url 错 / 网络不通 | 检查 Key、`base_url` 以 `/v1` 结尾；先“自动检测主机 API”或“暂用 MockLLM” |
| 模型未就绪 | 精简克隆未带 `models/` | `python scripts/fetch_model.py`，或设置 `MODEL_BUNDLE_URL`/Release；`python start.py --fetch-model` |
| 模型拉取失败 | 未配置 Release / 网络 | 本地运行 `python scripts/export_release.py` 生成 `dist/`；或用 `--bundle dist/...` |
| 回答没有分数 | 未调 `predict_state` 或调用失败 | 看“工具轨迹”；失败时回答应说明，不编造 |
| 计划有未排入 | 时段不足/固定事件/低状态高负荷任务 | 看 `unscheduled` 原因与备选；调整时段/优先级/当前状态 |
| 预测分数没变 | 纠正睡眠但保留 Fitbit（user_report） | 设计如此；改用手动/健康App来源显式覆盖，或看“原预测保留”说明 |
| 健康App数据是真实的吗 | 不是，`data/virtual_health/` 是合成数据 | 仅模拟健康软件接入；不训练、不冒充真实数据 |
| 为什么不用 Streamlit | 环境未安装 Streamlit | 标准库 HTTP + 原生前端；`EnergyAgent.run()` 不变 |
| 训练/画图环境问题 | 本机 numpy BLAS 与 matplotlib 不兼容 | 训练/UI/评估不依赖 matplotlib；`scripts/make_plots.py` 用另一 Python |
| 修改后没生效 | 浏览器缓存/Agent 未重载 | 设置保存会热重载；静态资源强刷；改 Python 代码需重启 `start.py` |

### DEEPSEEK_API_KEY 带引号问题（本机 2026-12-29 排查）

- **现象**：`python scripts/check_llm.py` 显示 `DEEPSEEK_API_KEY` present 但 `valid=False`，错误为 `Authentication Fails, Your api key: ****491" is invalid`（末尾带 `"`）。
- **原因**：Windows **机器环境变量** `HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment\DEEPSEEK_API_KEY` 的 `REG_SZ` 值被存成了 `"sk-…6491"`（**包含字面量双引号**，37 字符；实际 key 35 字符）。请求把引号一起当成了 Bearer token，所以 401；去掉引号后同一个 key 返回 200，**key 本身有效**。
- **项目修复**：`src/agent/llm.py` 新增 `normalize_api_key()`，在读取进程环境、Windows 用户/机器环境、`.env`、DSH 凭据时都去掉首尾空白和引号；`scripts/check_llm.py` 现在显示 DEEPSEEK `valid=True`，`auto` 会优先用 DeepSeek 官方 `deepseek-chat`。Windows 持久化环境改为**用户优先、机器兜底**（与 Windows 新进程的用户覆盖机器规则一致）。
- **彻底清理（二选一）**：

```powershell
# A. 有管理员权限：清理机器级值（推荐）
# 以“管理员身份”打开 PowerShell，然后：
$k = [Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY', 'Machine')
[Environment]::SetEnvironmentVariable('DEEPSEEK_API_KEY', $k.Trim().Trim('"'), 'Machine')
# 之后重新打开终端/DSH；check_llm.py 应显示 ***6491 valid=True

# B. 没有管理员权限：写一个干净的用户级值，覆盖机器级
$k = [Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY', 'Machine')
[Environment]::SetEnvironmentVariable('DEEPSEEK_API_KEY', $k.Trim().Trim('"'), 'User')
# 本项目会优先读取用户级值；新开的终端/程序也会用用户级覆盖机器级
```

- **不改环境变量的临时方案**：`python start.py --setup` 或网页 **⚙ 设置 / API** 填入干净 key（写入 `.env`，`LLM_API_KEY` 优先级最高）；或继续用有效的 `TONGJI_AI_API_KEY`。
- **不要**用 `setx DEEPSEEK_API_KEY "\"sk-...\""` 这类嵌套引号写法；用 `[Environment]::SetEnvironmentVariable` 最稳。不要把 key 写进 README/日志/命令历史。

---

## 13. 已知限制与文档索引

### 已知限制

1. 睡眠质量 0.560 仍略弱于个人 7 日中位数 0.522；纯个人基线不替换模型，差距如实报告。
2. 冷启动仅与全局中位数持平（0.779/0.557/0.552），是 population prior，不是个性化预测。
3. known-user test 仅 14 人/452 行；验证 22 人与测试 14 人不同；0.01–0.02 差异需谨慎。
4. 真实 LLM 评估 21 条全过，但任务集小、由本项目编写；真实延迟均值 15.1s、P95 62.5s（波动）；历史评估使用 TONGJI `DeepSeek-V4.1-Flash`；官方 DeepSeek 已完成单轮工具调用 smoke test，21 条完整评估尚未重跑。
5. 健康App数据是模拟的；真实健康软件接入需授权/隐私合规。
6. AWARE 屏幕/通话/活动识别未纳入；天气/事件未单独消融。
7. 报告/视频/团队分工/zip 命名仍需人工定稿；草稿/模板在 `docs/`。

### 文档索引

| 文档 | 内容 |
|---|---|
| [docs/模型_工具_LLM_工作流说明.md](docs/模型_工具_LLM_工作流说明.md) | 面向读者的原理/术语/模型/工具/LLM/完整工作流 |
| [docs/GitHub上传指南.md](docs/GitHub上传指南.md) | 手把手：Git 安装、提交、创建仓库、push、Release、验证、常见错误 |
| [docs/report_draft.md](docs/report_draft.md) | 课程报告草稿（可编辑） |
| [docs/demo_video_script.md](docs/demo_video_script.md) | 3–5 分钟演示视频脚本 |
| [docs/demo_transcript.md](docs/demo_transcript.md) | 真实 LLM 演示对话记录 |
| [docs/README_详细版.md](docs/README_详细版.md) | 旧版详细说明（归档；含更细的验收/复现记录） |
| [docs/llm_check.txt](docs/llm_check.txt) | 主机 API 检查结果（脱敏） |
| [eval/real/](eval/real/) / [eval/mock/](eval/mock/) | 真实 LLM / MockLLM 评估 |
| [models/tool_manifest.json](models/tool_manifest.json) | 9 个工具 Schema + 模型 artifact 接口 |
| [dist/README.md](dist/README.md) | 模型包上传/拉取说明 |

### 数据引用

Zhao, Chong; Cardei, Maria; Clark, Matthew; Yan, Runze; Doryab, Afsaneh. *Biobehavioral Rhythms in Everyday Life: Data and Models for Capturing Cyclic Behavior in Naturalistic Settings.* Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies (IMWUT), 2025. DOI: [10.1145/3770698](https://doi.org/10.1145/3770698). Dataset: <https://github.com/HAI-lab-UVA/Human-Rhythms-Dataset>.

本项目仅用于课程作业；状态预测是日级自评估计，不是医学诊断，不做因果结论。
# college_students_planning_agent_tryout0


