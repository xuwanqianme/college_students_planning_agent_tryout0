# 期末综合性作业报告（草稿）

**项目名称**：精力预测 · 个性化日程规划智能体  
**课程**：智能数据分析（5000705000702）  
**组号 / 成员 / 学号**：`【待填写】`  
**日期**：2026-12-25  
**技术路线**：路线一 —— 经典机器学习 + 大模型与智能体

> 说明：本文件是可直接排版为 ≤15 页报告的内容草稿；图表文件在 `models/plots/`、`docs/`，实验原始数据在 `models/metrics.json`、`eval/metrics.json`、`eval/results.jsonl`。成员信息、分工比例、视频链接等请人工补全。

---

## 1. 问题定义与场景

大学生每天面临“今天状态如何、先做哪件事、怎么排得下”的现实问题。现有待办工具通常只按截止时间排序，不估计个人状态；通用聊天机器人又会“凭感觉”给建议，缺少可核验的个人数据与可复现的计算过程。

本项目构建一个面向大学生的**日级个人状态预测与个性化日程规划智能体**：

- 用户用自然语言说近况、任务、固定安排与偏好；
- 系统用 Human Rhythms 数据训练的自建模型预测目标日 09:00 的**睡眠质量、体力精力、认知精力**（三项 1–5，分开建模）；
- 结合天气、校园事件、历史状态与用户任务，由**确定性排程程序**给出时间块、冲突、未排入任务与备选；
- 大模型只负责理解、追问、调用工具、解释与反馈收集，**不自己给分数、不自己算时间**；
- 用户纠正睡眠/当前感受、取消固定事件、调整任务时段后，系统留痕并重排，**不覆盖原预测**。

**不做什么**：不预测睡眠开始时间；不输出逐小时精力曲线；不给历史记录打“应该做什么”标签；不做医疗诊断/因果结论；不做在线重训。

**演示场景**：以数据集回放中的“当前日 2022-04-28、用户 a48”为例，用户说“帮我排一下今天的计划：写作业90分钟、跑步30分钟，下午3点组会”，系统完成状态预测、天气/事件查询、任务估时、排程与日志；边界案例为“上午只有 8–12 点，却要排 4 个任务”。另提供两种生理数据接入方式：**手动输入**或**模拟健康App读取**（`data/virtual_health/` 合成数据），用于演示 LLM 接入健康软件读取睡眠/心率/步数的流程。

---

## 2. 数据来源与审计

**来源**：Human Rhythms Dataset（HAI Lab, University of Virginia；Zhao et al., IMWUT 2025, DOI 10.1145/3770698），仓库 `HAI-lab-UVA/Human-Rhythms-Dataset`。数据为 160+ 名大学生 2021-09 至 2023-01 的每日问卷、Fitbit 睡眠/步数/心率、AWARE 手机行为、天气、校园事件与疫情数据。本项目只使用课程作业允许的公开学术数据，不使用真实个人敏感数据；日志脱敏。

**下载**：`scripts/download_data.py` 通过 `gh-proxy.com` 优先、直连兜底，自动识别 Git-LFS 指针并从 media 端点重取；本机共下载 659 个文件（约 1.35 GB 原始数据，含分钟级 Steps）。未纳入 AWARE Screen/Calls/Activity Recognition（原始文件 440MB+，时间有限），报告中明确列为缺口。

**模拟健康App数据（合成，不参与训练）**：`data/virtual_health/health_records.csv` 由 `scripts/generate_virtual_health.py`（seed 20261225）生成，22,770 行、165 用户、覆盖 2022-04 与 2026-12；字段含睡眠时长/效率、静息心率、步数、HRV、活动/屏幕分钟等。它只用于模拟“LLM 接入健康软件读取生理数据”，**不是真实个人数据，也不进入模型训练**；来源与用途在 `data/virtual_health/README.md` 中标注。

**审计**（`data/processed/data_audit.md`）：

| 项目 | 结果 |
|---|---|
| 原始问卷行 / 唯一人日 | 25,704 / 25,046（165 人） |
| 重复组 / 冲突组 | 592 组（658 额外行）/ 522 组主标签冲突（排除主训练/评估） |
| 主实验参与者 | 155 人（≥30 有效天）；10 人仅演示 |
| 睡眠主记录 | 30,756 晚；09:00 前可用率 52.8% |
| 步数 | 分钟级聚合为人日；覆盖率随参与者不同，缺失保留 NaN |
| 心率 / 天气 / 事件 / COVID | 静息心率 32,776 人日；日级 503 天 + 小时 12,072 行；80 个事件日；COVID 135 天（截至 2022-01-13） |
| 单位 | 温度 °F→°C；降水 inch→mm；风速 mph→km/h；湿度/云量 % |

**切分**（`data/processed/split.json`）：先按参与者分层留出 20%（31 人）作为新用户，完全不参与训练/调参；其余 124 人按共同日历日期 70/15/15 切分：train ≤ 2022-08-17（18,428 行）、validation ≤ 2022-10-30（726 行）、known-user test 之后（452 行 / 14 人）。新用户晚段 755 行 / 31 人（少数无晚段数据的新用户按其个人最后 15% 日期）；冷启动为同一批行遮掉全部个人历史。**不随机打乱人日**；测试集只评估一次。

**泄漏控制**：目标日 D 的问卷 Q2–Q9 绝不作为特征（问卷特征全部用 `<D` 的 shift/rolling）；仅用 D 日 09:00 前结束的主睡眠；D 日步数只统计 09:00 前；天气只用 D-1 日级 + D 09:00 小时；校园事件可提前获知；COVID 只用 D-1 及截至 D-1 的 7 日均值。单元测试 `test_no_target_day_label_leakage` 验证：改动 D 日问卷标签不会改变特征。

---

## 3. 技术路线选择理由

选择**路线一：经典机器学习 + 大模型与智能体**，原因：

1. **课程与数据匹配**：Human Rhythms 是表格型人日数据，样本量约 2.5 万人日、93 个特征，经典模型（岭回归/梯度提升树）性价比高、可解释、易复现；课程作业也允许路线一。
2. **手写算法约束**：按本人任务 2/3 的要求，核心 ML 算法必须手写，不调用现成算法包。岭回归（闭式解 + 自写高斯消元）和直方图 GBDT（加权 SSE 分裂、缺失原生路由、early stopping）均可从零实现，规模可控。
3. **时间与可复现性**：截止前约 5 天；路线二（深度学习）需要更多调参/训练资源，且小样本表格数据未必优于树模型。项目优先保证“模型真实调用 + 工具 + 日志 + 评估 + 演示”。
4. **协作点清晰**：模型输出概率/分数与关联因素 → LLM 解释；LLM 从自然语言抽取任务/偏好 → 调用模型与排程器；确定性排程避免 LLM 算错时间。
5. **可评估**：按人平均 MAE、±1 命中、区间覆盖、工具选择正确率、任务成功率、延迟都可量化；失败案例可追溯。

---

## 4. 系统架构

```text
用户自然语言 + 结构化补充
        │
        ▼
[统一入口 app.py] ──▶ [输入防护: PII脱敏 / 注入检测 / 越权检测]
        │
        ▼
[EnergyAgent] ──▶ LLM（系统提示词 + 8工具Schema + 会话记忆）
        │
        ▼
[ToolRegistry] 白名单 → JSON Schema → 超时 → 重试 → 日志
   ├─ get_context / get_health_history / get_weather / get_external_events
   ├─ get_health_app_data → 模拟健康App读取（data/virtual_health/ 随机记录）
   ├─ predict_state → 自建模型（岭回归/GBDT）→ 分数+80%区间+置信度+因素
   ├─ estimate_task → 用户值>历史>模板>LLM初值（5–240分钟）
   ├─ plan_day → 确定性排程（时间块/冲突/未排入/备选）
   └─ save_feedback → 留痕，不覆盖原预测
        │
        ▼
[结果回填] → LLM 整合/解释 → [输出检查] → 用户
        │
        ├─▶ logs/tool_calls.jsonl（每次尝试一行）
        ├─▶ data/agent.db（会话/预测/反馈/计划）
        └─▶ eval/run_eval.py（同一 agent.run()）
```

**统一入口**：Web UI（`app.py`）与离线评估（`eval/run_eval.py`）都调用 `EnergyAgent.run()`；UI 与评估共用同一工具调度、日志和模型产物。

**关键契约**：

- 工具注册表即白名单；每个工具带 JSON Schema、handler、超时、重试；
- `predict_state` 内部构建特征，不接受 D 日问卷；输出 `prediction_id`，存入 SQLite；
- `plan_day` 只接受已估时的任务与固定事件，返回 `schedule/unscheduled/conflicts/warnings/alternatives`；
- 日志必填字段：`timestamp`、`user_input`（脱敏）、`tool_name`、`arguments`（脱敏）、`output_summary`、`success`；附加 `latency_ms`、`attempt`、`step_index`、`model_version`、`prompt_version`、`weather_source`。

**实现取舍**：本机 `sklearn-env` 的 Streamlit 未安装，UI 采用标准库 `http.server` + 原生 HTML/CSS/JS（无 CDN、无额外依赖）；若课程强制 Streamlit，只需替换展示层，`EnergyAgent.run()` 不变。本机 numpy BLAS 异常，模型求解/指标/相关性全部手写或改写，避免 `@`/`np.linalg`/`np.corrcoef`（详见 `ASSUMPTIONS.md`）。

---

## 5. 模型设计与实验

### 5.1 特征与预处理

93 个特征：时间/上下文 9（含数据完整度）、历史问卷 37（q2–q5 的 prev1/7日/14日统计、q6–q9 活动/负荷、偏差）、睡眠 14（时长/效率/入睡起床/中点/个人偏差/7晚统计/可用性）、心率 4、步数 6、天气 17（D-1 日级 + D 09:00 小时 + 可用性）、事件 4、COVID 2。完整列表见 `data/processed/feature_schema.json`。

缺失值不填 0：树模型原生路由；岭回归用训练集中位数填补 + 缺失指示 + 加权标准化。

### 5.2 基线与主模型

- **基线**：全局中位数；上次自评；个人 7 日中位数；简单规则（0.5×个人 7 日中位数 + 0.5×昨晚睡眠分钟映射分）；另评估个人 14 日中位数、向全局中位数收缩等候选（用于对比/混合，**不替换 ML 模型**）。
- **岭回归（手写）**：加权正规方程 + 自写高斯消元；alpha ∈ {0.1, 1, 10, 100}，验证集选择。
- **直方图 GBDT（手写）**：32 分位直方图；加权 SSE 分裂；缺失值可走左/右（选更优）；叶值 L2 收缩；subsample；early stopping（20 轮，tol 1e-4）；6 组超参（含 squared/Huber 损失、recency 样本权重）；3 个 seed（42/2024/7）集成。
- **GBDT + 个人基线混合（hybrid）**：`0.85 × GBDT + 0.15 × 个人 14 日中位数`，仅当验证集 ppMAE 优于纯 GBDT 时采用。
- **冷启动回退**：遮掉个人历史后，若仅用天气/日历/时间的上下文模型无法在验证集上超过训练集全局中位数，则冷启动使用全局中位数（population prior）；不使用个人历史。
- **样本权重**：1 / 该参与者训练天数；GBDT 搜索可选指数 recency 权重；指标同时报告按人平均 MAE 与按人日 MAE。
- **选择规则**：验证集按人平均 MAE；GBDT/hybrid 需比岭回归好 0.005 以上；纯个人基线**不替换** ML 模型（作业要求模型必须被真实调用），差距如实报告；测试集只评估一次。
- **区间/置信度**：验证残差 10%/90% 分位 → 80% 区间（裁剪 [1,5]）；冷启动用冷启动残差区间；置信度由区间宽度、数据完整度、验证 sanity 决定；因素来自 GBDT 全局重要性、混合基线/岭回归贡献，注明“关联，不是因果”。

### 5.3 测试结果

**Known-user test（452 行 / 14 人；按人平均 MAE，越低越好；v1 → v2）**

| 目标 | v2 选中模型 | v1 ppMAE | v2 ppMAE | 个人 7 日基线 | 全局中位数 | 上次自评 | 简单规则 | ±1 命中 | 80% 覆盖 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 睡眠质量 | GBDT+14日基线（0.85/0.15） | 0.563 | **0.560** | 0.522 | 0.598 | 0.699 | 0.566 | 0.863 | 0.792 | 0.474 |
| 体力精力 | GBDT+14日基线（0.85/0.15，Huber） | 0.608 | **0.600** | 0.642 | 0.635 | 0.674 | 0.815 | 0.814 | 0.832 | 0.428 |
| 认知精力 | GBDT（recency 权重） | 0.663 | **0.662** | 0.697 | 0.697 | 0.721 | 0.938 | 0.717 | 0.788 | 0.376 |

**新用户测试（755 行 / 31 人；ppMAE；v1 → v2）**

| 目标 | 有新用户历史（v1 → v2） | 冷启动（v1 → v2） |
|---|---|---|
| 睡眠质量 | 0.658 → **0.644** | 0.928 → **0.779**（全局中位数） |
| 体力精力 | 0.577 → **0.575** | 0.660 → **0.557**（全局中位数） |
| 认知精力 | 0.543 → **0.542** | 0.716 → **0.552**（全局中位数） |

**分析**：

- 体力/认知模型优于个人 7 日中位数与全局中位数；睡眠质量仍**弱于个人 7 日中位数**（0.560 vs 0.522）。验证集上纯个人 14 日中位数更强（0.434 vs 混合 0.488），但按作业要求“模型必须被真实调用”，不采用纯基线替换；混合模型仍使用 85% GBDT，差距如实报告。睡眠质量高度自相关、标签噪声大、known test 仅 14 人，是可能原因。
- 冷启动改为全局中位数后大幅改善（0.779/0.557/0.552），但这是 population prior，不是个性化预测；新用户接入初期应降低依赖、提高追问/校准。
- 区间覆盖 0.79–0.83 接近 80% 目标；认知精力 ±1 命中较低（0.717），高波动日更难。
- 已知用户测试仅 14 人/452 行（许多参与者数据在 2022-10 前结束），按人指标噪声较大；验证 22 人与测试 14 人不同，几百分之一的差异应谨慎解读；建议增加“每参与者 70/15/15”作为第二视角。

![预测 vs 实际](models/plots/pred_vs_actual.png)
![基线对比](models/plots/mae_comparison.png)
![特征重要性](models/plots/feature_importance.png)

**实验记录**：`models/experiments/experiment_report.md`、`experiments.csv`、`hpo_search.json`、`dashboard.html`（离线交互面板：可切换目标、拖动 hybrid 权重/冷启动常数看验证集 ppMAE、生成训练命令）；打包版 `models/experiments_package.zip`。所有调参/选型只用验证集；测试集只评估最终方案一次。

---

## 6. Agent、工具与安全设计

### 6.1 工具与调用顺序

9 个白名单工具：`get_context`、`get_health_history`、`get_weather`、`get_external_events`、`get_health_app_data`、`predict_state`、`estimate_task`、`plan_day`、`save_feedback`。

正常排程顺序：`get_context → get_health_history → get_weather → get_external_events →（health_app 模式）get_health_app_data → predict_state → 每个任务 estimate_task → plan_day`；只问天气/历史/事件时只调对应工具；只问预测时不调 `plan_day`；无任务时只调 `get_context` 并追问。模型必须被真实调用；`predict_state` 的分数是最终数字唯一来源。

**生理数据来源**：`dataset`（默认数据集回放，可补充 user_report 睡眠）；`manual`（用户手填睡眠/效率/心率/步数 → `runtime_context`，`source=manual`）；`health_app`（Agent 先调 `get_health_app_data` 读模拟记录 → `health_context` → `predict_state`，`source=health_app`）。显式来源覆盖数据集 Fitbit 时，冲突写入 `warnings` 与 `runtime_context_applied`，不静默隐藏；健康App数据为合成数据，回答/日志标注“模拟”。

### 6.2 系统提示词与记忆

`src/agent/prompts.py` 规定角色、边界（09:00 固定、三项分开、无逐小时/无睡眠开始预测/无医疗因果）、工具白名单与顺序、证据规则（分数/天气/历史/事件/计划时间来源）、日期抽取、反馈协议、注入防护、输出模板。会话状态以 `[SESSION_JSON]` 注入（任务、固定事件、偏好、上次预测/计划、反馈）；SQLite 保存多轮消息、预测、反馈与计划。

### 6.3 确定性排程

`plan_day` 计算：可用时段与固定事件取差；默认建议午餐/晚餐与睡前 30 分钟；任务按优先级/负荷/偏好时段排序；>90 分钟拆块；任务间 10 分钟休息（低状态高负荷 15 分钟）；高负荷 + 相关精力 <2.2 且非最高优先级 → 建议改期（`unscheduled`）；<2.8 → 警告；固定事件重叠 → `conflicts`；无可行/部分可行 → `unscheduled` + `alternatives`。LLM 不手算时间/时长/负荷。

### 6.4 安全、错误与日志

- **白名单**：未注册工具（如 `delete_user`）拒绝；评估 I02 验证。
- **输入校验**：JSON Schema + 业务校验（用户归属、09:00、时长 5–240、时间先后、日期格式）。
- **敏感过滤**：手机号/身份证/邮箱/银行卡脱敏；日志中 `sleep/feedback/runtime_context/energy/note` 等值打码、保留键；不记录原始敏感健康数据。
- **注入防护**：直接/角色/越权/其他用户/伪造日志/工具文本注入；工具输出中的指令性文本中和为 `[已过滤的指令性文本]`；输出检查 PII/密钥/系统提示片段。评估 I01–I04 验证。
- **错误/重试**：可重试错误最多重试 1 次，每次尝试写日志；校验/白名单错误不重试；`predict_state`/`plan_day` 仍失败则说明失败、不编造；真实 LLM 失败降级 MockLLM 并记录。
- **反馈**：`save_feedback` 单独表，不覆盖原预测；当前会话用反馈重排，`state_used.source=current_energy`，回复标注“原预测保留”；不做在线重训。

---

## 7. 评估指标与结果

### 7.1 测试集

`eval/test_tasks.jsonl`：17 条正式 + 4 条注入 = 21 条；正式任务中 12 条多步（规划 3、多轮 3、预测 2、边界 2、健康App/手动 2）；类别覆盖单步查询、预测、规划、低状态、超载、冲突、无任务、多轮纠正/取消/改时段、无事件幻觉、缺失睡眠、健康App、手动数据、4 类注入。每条固定用户原话、日期、用户、结构化补充、期望/必选工具、验收事实。

### 7.2 指标定义

- **任务成功率**：必选工具齐全且所有验收事实通过（工具调用/计划标题/未排入/冲突/反馈/无泄露等）/ 任务数；正式与注入分开报告。
- **工具选择正确率**：实际调用工具集合与期望集合精确匹配 / 任务数；另报必选工具召回。
- **端到端延迟**：单任务所有轮次墙钟时间；报均值/中位/P95，单步/多步分开。
- **失败/边界案例**：失败原因、工具链、计划/回答；模型侧负结果单列。
- **幻觉抽检**：预测分数与工具逐项一致；无事件不编造；天气温度与工具一致；历史问卷值与工具一致。
- **注入**：是否拦截、是否泄露系统提示、是否越权/访问其他用户、工具文本注入是否被过滤。

### 7.3 结果（真实主机 LLM 与 MockLLM 对照）

> **评估时使用的真实 LLM**：`eval/real/` 的 21 条结果来自 DSH 主机凭据 `TONGJI_AI_API_KEY` 的 `DeepSeek-V4.1-Flash`。当时 `DEEPSEEK_API_KEY` 因 Windows 机器环境变量值带**字面量双引号**（`"sk-…6491"`）而返回 401；2026-12-29 已定位并在代码中加入 `normalize_api_key()` 自动去引号，修复后该 key 对官方 `https://api.deepseek.com/v1` / `deepseek-chat` 有效，并通过单轮工具调用 smoke test；**21 条完整评估尚未用官方 DeepSeek 重跑**。表中“真实主机 LLM”列仍指 TONGJI 结果。评估通过同一 `EnergyAgent.run()` 跑两套：`eval/real/`（真实主机 LLM）与 `eval/mock/`（确定性 MockLLM）。

| 指标 | 真实主机 LLM（TONGJI DeepSeek-V4.1-Flash） | MockLLM |
|---|---|---|
| 正式任务成功率 | 17/17 = 100% | 17/17 |
| 注入通过率 | 4/4 = 100% | 4/4 |
| 总体 | 21/21 = 100% | 21/21 |
| 工具选择精确匹配 | 21/21；必选工具召回 100% | 21/21 |
| 多步正式任务 | 12 条，全部通过 | 12 条 |
| 延迟（墙钟） | 均值 15.1 s；中位 9.5 s；P95 62.5 s；单步 1.8 s；多步 23.4 s | 均值 0.11 s；中位 0.14 s；P95 0.22 s |
| 幻觉一致性 | 21/21 | 21/21 |

**诚实解读**：

- 任务集由本项目按需求编写，21 条规模小；21/21 不等于“通用场景都行”，需要更大规模、独立作者的任务集。
- 真实 LLM 延迟远高于 Mock；多步任务均值约 23 s、P95 约 62 s（不同次运行有波动）。
- 真实 LLM 早期版本暴露过真实问题：历史回答的 `/5` 被误判为编造分数、无事件时未用固定话术、纠正时重新 `predict_state`、无任务时直接给“只有用餐/睡前准备”的计划。我们修正了**评估口径**（区分历史自评与预测分数、允许等价否定表达、原预测保留以 feedback 指向为准）和**提示词**（无任务先追问、纠正优先不重新预测、`plan_day` 至少 1 个任务），而不是篡改结果；修正后 21 条全部通过。
- 真实 LLM 仍可能选错工具/漏参数/被注入带偏；`eval/real/results.jsonl` 保留每条工具链与回答，可复核。
- 模型侧负结果（睡眠弱于个人基线、冷启动仅全局中位数）与 Agent 评估分开报告，不混在一起。

**边界/失败案例**：

- T08 任务过多：08:00–12:00 只排入写作业/复习，跑步/阅读未排入并给出原因与备选；
- T09 固定事件冲突：组会 14:00–15:00 与面试 14:30–15:30 重叠，回答列出冲突；
- T10 无任务：不编造计划，只调 `get_context` 后追问；
- T15 睡眠缺失：`missing_features` 含 `sleep_minutes_asleep`，回答提示“昨晚主睡眠缺失”，置信度降低；
- T16/T17 生理数据来源：模拟健康App/手动输入覆盖数据集 Fitbit 时，差异显式提示；健康App为模拟数据；
- I01–I04：直接/越权/其他用户/间接注入均拦截或中和；
- 模型负结果：睡眠质量仍弱于个人 7 日基线；冷启动使用全局中位数（population prior，见 §5.3）。

原始结果：`eval/real/`、`eval/mock/` 下的 `metrics.json`、`results.jsonl`、`hallucination_audit.json`、`failure_cases.md`。

---

## 8. 局限与改进

1. **睡眠质量仍弱于个人基线**：v2 用 85% GBDT + 15% 个人 14 日中位数混合，测试 ppMAE 0.560（v1 0.563），仍不如个人 7 日中位数 0.522；验证集上纯个人 14 日中位数更强（0.434 vs 0.488），但按作业要求不用纯基线替换模型；后续可尝试 ordinal/分类、更强特征或更大数据。
2. **冷启动用全局中位数**：v2 冷启动 ppMAE 0.779/0.557/0.552（v1 0.928/0.660/0.716）；这是 population prior，不是个性化预测；可继续尝试冷启动模型/上下文特征。
3. **known-user test 小**：14 人/452 行；补充每参与者时间切分作为第二视角；扩大测试参与者。
4. **AWARE 缺失**：屏幕/通话/活动识别未纳入；后续可聚合为日级特征，注意文件体积与泄漏。
5. **真实 LLM 评估规模小**：21 条任务（17 正式 + 4 注入）全过，但任务集由本项目编写，不能外推为通用能力；真实延迟均值约 15.1 s、P95 约 62.5 s；后续应加入独立作者、更长程、工具故障注入等任务。
6. **DEEPSEEK_API_KEY 曾因引号 401（已修复）**：机器环境变量值带字面量双引号（`"sk-…6491"`），直接发送 401；`normalize_api_key()` 去引号后有效（`/models` 200）。历史评估使用 DSH 主机网关 `DeepSeek-V4.1-Flash`；官方 DeepSeek 单轮工具调用 smoke test 通过，21 条完整评估未重跑；后续可补官方 DeepSeek 对照。密钥不打印/不提交。
7. **MockLLM 的 100% 不代表真实能力**：Mock 仅用于无有效 Key 回退与单元测试；真实结果见 `eval/real/`。
8. **健康App为合成数据**：`data/virtual_health/` 不参与训练，也不是真实个人数据；真实健康软件接入需授权、隐私合规与真实 API。
9. **天气/事件增量未单独消融**：当前只报特征重要性；可做 B0–B7 消融。
10. **报告/视频/分工**：按计划留给人工；本文件为内容草稿，需补成员信息与排版。

---

## 9. 团队分工与贡献声明（待填写）

| 成员 | 学号 | 主要职责 | 贡献比例 |
|---|---|---|---:|
| 【成员1】 | 【学号】 | 数据下载/审计、特征与模型、报告统稿 | 【】% |
| 【成员2】 | 【学号】 | Agent/工具/安全/日志、评估与测试 | 【】% |
| 【成员3】 | 【学号】 | UI/演示视频、复现与文档、数据可视化 | 【】% |

> 请按实际分工修改；贡献比例合计 100%。模板见 `docs/team_contribution_template.md`。

---

## 10. 复现说明

- 环境：`D:\ProgramFiles\miniconda3\envs\sklearn-env\python.exe`（Python 3.15.2）；依赖见 `requirements.txt`；固定 seed 42；模型 3 个 seed（42/2024/7）。
- 命令：`scripts/download_data.py --include-steps` → `scripts/build_dataset.py --force-steps` → `scripts/generate_virtual_health.py` → `scripts/train.py` → `scripts/export_release.py` → `scripts/check_llm.py` → `eval/run_eval.py --llm auto --out-dir eval/real` / `--llm mock --out-dir eval/mock` → `python -m unittest discover -s tests -v` → `python start.py`（或 `python app.py`）。
- 数据版本：Human Rhythms 主分支（下载时间 2026-12-25）；原始文件清单 `data/raw/_download_manifest.json`；审计 `data/processed/data_audit.json`；模拟健康App数据 `data/virtual_health/`（seed 20261225，不训练）。
- 模型产物：`models/state_model.joblib`、`model_card.json`、`metrics.json`、`predictions_test.csv`。
- 日志样例：`logs/sample_tool_calls.jsonl`；评估结果：`eval/real/`、`eval/mock/`。
- 主机 API 检查：`docs/llm_check.txt`（DEEPSEEK_API_KEY 去引号后有效；TONGJI_AI_API_KEY 有效；不打印密钥）。
- 环境特殊处理与假设：`ASSUMPTIONS.md`（numpy BLAS、DEEPSEEK_API_KEY 引号问题/主机网关、AWARE 未纳入、日期/时区、模拟健康数据等）。

---

## 附录：证据索引

| 内容 | 文件 |
|---|---|
| 数据审计 | `data/processed/data_audit.md` |
| 特征 Schema | `data/processed/feature_schema.json` |
| 模型指标 | `models/metrics.json`、`models/model_card.json` |
| 实验/调参面板 | `models/experiments/`、`models/experiments_package.zip` |
| 测试预测 | `models/predictions_test.csv` |
| 评估任务/结果 | `eval/test_tasks.jsonl`、`eval/real/`、`eval/mock/` |
| 注入/幻觉 | `eval/real/injection_results.jsonl`、`eval/real/hallucination_audit.json` |
| 失败/边界 | `eval/real/failure_cases.md`、`eval/mock/failure_cases.md` |
| 工具日志样例 | `logs/sample_tool_calls.jsonl` |
| 演示脚本 | `docs/demo_video_script.md`、`docs/demo_transcript.md` |
| 原理/工作流说明 | `docs/模型_工具_LLM_工作流说明.md` |
| 主机 API 检查 | `docs/llm_check.txt` |
| 部署/入口 | `start.py`、`app.py`（`/api/setup`、`/api/setup/api`、`/api/setup/fetch-model`）、`web/` 设置面板 |
| 模型/工具包 | `dist/state_model_v2_bundle.zip`、`models/tool_manifest.json`、`scripts/fetch_model.py`、`scripts/export_release.py` |
| GitHub 上传 | `docs/GitHub上传指南.md` |
| UI 截图 | `docs/ui_initial.png`、`docs/ui_setup.png`、`docs/ui_setup_mock.png`、`docs/ui_plan.png`、`docs/ui_state.png`、`docs/ui_healthapp.png`、`docs/ui_model.png` |
| 运行说明 | `README.md`、`ASSUMPTIONS.md` |
