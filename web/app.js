/* 精力预测 · 日程规划智能体 — front-end controller */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const DEFAULT_TASKS = [
    { title: "写作业", category: "assignment", duration_minutes: 90, priority: "high", energy_demand: "high", preferred_window: "any" },
    { title: "跑步", category: "exercise", duration_minutes: 30, priority: "medium", energy_demand: "high", preferred_window: "evening" },
  ];
  const DEFAULT_EVENTS = [{ title: "组会", start: "14:00", end: "15:00", energy_demand: "medium" }];

  const TARGET_LABEL = { sleep_quality: "睡眠质量", physical_energy: "体力精力", cognitive_energy: "认知精力" };
  const TARGET_CLASS = { sleep_quality: "sleep", physical_energy: "phy", cognitive_energy: "cog" };
  const ENERGY_LABEL = { high: "高", medium: "中", low: "低" };
  const PRIORITY_LABEL = { high: "高", medium: "中", low: "低" };
  const TYPE_LABEL = { task: "任务", fixed: "固定", break: "休息", meal: "用餐", wind_down: "睡前" };

  let META = null;
  let USERS = [];
  let SESSION = "";
  let CURRENT_RESULT = null;
  let BUSY = false;
  let HEALTH_APP_RECORD = null;
  let SETUP = null;
  let SETUP_DISMISSED = false;

  // ---------------- helpers ----------------
  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    let data = null;
    try { data = await res.json(); } catch (e) { data = { error: "响应解析失败" }; }
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function fmtNum(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function pct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return (Number(v) * 100).toFixed(1) + "%";
  }

  function shortTs(ts) {
    if (!ts) return "";
    return String(ts).replace("T", " ").slice(5, 19);
  }

  function setTab(name) {
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${name}`));
    if (name === "logs") loadLogs();
    if (name === "model") renderModel();
  }

  function setMode(mode) {
    const pill = $("#modePill");
    if (!pill) return;
    pill.classList.remove("mock", "real", "guard");
    if (mode === "guardrail") {
      pill.textContent = "安全拦截";
      pill.classList.add("guard");
      pill.title = "输入触发注入/越权规则，Agent 未调用任何工具";
    } else if (String(mode).startsWith("mock")) {
      pill.textContent = mode === "mock_fallback" ? "MockLLM 降级" : "MockLLM 模式";
      pill.classList.add("mock");
      pill.title = "未检测到真实 LLM API Key；MockLLM 走同一 function-calling 工具协议。点击右上角“设置 / API”配置，或设置 DEEPSEEK_API_KEY / LLM_API_KEY 后自动切换真实大模型。";
    } else if (String(mode).startsWith("openai") || String(mode).startsWith("real")) {
      pill.textContent = "真实 LLM · " + String(mode).replace("openai:", "");
      pill.classList.add("real");
      pill.title = "OpenAI-compatible function calling";
    } else {
      pill.textContent = mode || "LLM";
    }
  }

  function updateSessionPill() {
    const el = $("#sessionPill");
    if (el) el.textContent = SESSION ? "session " + SESSION.slice(-10) : "session";
  }

  // ---------------- chat ----------------
  function addMessage(role, content, opts = {}) {
    const chat = $("#chat");
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "你" : (role === "system" ? "!" : "精");
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (opts.html) bubble.innerHTML = content;
    else if (role === "user") bubble.innerHTML = escapeHtml(content).replaceAll("\n", "<br/>");
    else bubble.innerHTML = formatAnswer(content);
    if (opts.meta) {
      const meta = document.createElement("div");
      meta.className = "muted small";
      meta.style.marginTop = "7px";
      meta.textContent = opts.meta;
      bubble.appendChild(meta);
    }
    wrap.appendChild(avatar);
    wrap.appendChild(bubble);
    chat.appendChild(wrap);
    chat.scrollTop = chat.scrollHeight;
    return wrap;
  }

  function addTyping() {
    const chat = $("#chat");
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";
    wrap.id = "typingMsg";
    wrap.innerHTML = '<div class="avatar">精</div><div class="typing"><span></span><span></span><span></span></div>';
    chat.appendChild(wrap);
    chat.scrollTop = chat.scrollHeight;
  }

  function removeTyping() {
    const t = $("#typingMsg");
    if (t) t.remove();
  }

  function formatAnswer(text) {
    const lines = String(text ?? "").split(/\r?\n/);
    let html = "";
    let inList = false;
    const closeList = () => { if (inList) { html += "</ul>"; inList = false; } };
    for (const raw of lines) {
      const line = raw.replace(/\s+$/, "");
      if (!line.trim()) { closeList(); continue; }
      if (/^【.+】$/.test(line.trim())) {
        closeList();
        html += `<h4>${escapeHtml(line.trim())}</h4>`;
      } else if (/^-\s+/.test(line.trim())) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${escapeHtml(line.trim().slice(2))}</li>`;
      } else if (/^目标日：/.test(line.trim())) {
        closeList();
        html += `<p><b>${escapeHtml(line.trim())}</b></p>`;
      } else {
        closeList();
        html += `<p>${escapeHtml(line.trim())}</p>`;
      }
    }
    closeList();
    return html || "<p>（空回复）</p>";
  }

  function welcome() {
    const modeText = META && String(META.llm_mode).startsWith("mock")
      ? "当前未检测到 LLM API Key，使用确定性 MockLLM（走同一工具协议）；配置 Key 后自动切换真实大模型。"
      : "当前使用真实大模型（OpenAI-compatible function calling）。";
    addMessage(
      "assistant",
      "你好！我是「精力预测 · 日程规划智能体」。\n\n我可以：\n- 用自建模型预测今天/目标日的睡眠质量、体力精力、认知精力（分数只来自 `predict_state`）；\n- 结合天气、校园事件、历史状态与你的任务，用确定性排程器排出今日计划、冲突与备选；\n- 支持你纠正睡眠/当前感受、取消固定事件、调整任务时段后重排，原预测保留、反馈留痕。\n\n左侧已预填一组示例任务（写作业、跑步、组会），可以直接点下面的快捷问题，或自己输入自然语言。\n\n" + modeText
    );
  }

  function setBusy(v) {
    BUSY = v;
    const btn = $("#sendBtn");
    if (btn) {
      btn.disabled = v;
      btn.textContent = v ? "处理中…" : "发送";
    }
  }

  async function sendMessage(text) {
    if (BUSY) return;
    const msg = String(text ?? "").trim();
    if (!msg) return;
    const input = $("#messageInput");
    if (input) input.value = "";
    addMessage("user", msg);
    addTyping();
    setBusy(true);
    const form = collectForm();
    try {
      const data = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({
          message: msg,
          session_id: SESSION,
          user_id: form.user_id,
          current_date: form.current_date,
          target_date: form.target_date,
          structured: form.structured,
        }),
      });
      removeTyping();
      SESSION = data.session_id || SESSION;
      updateSessionPill();
      CURRENT_RESULT = data;
      setMode(data.llm_mode);
      const metaBits = [];
      if (data.llm_mode) metaBits.push(String(data.llm_mode).startsWith("mock") ? "MockLLM" : "真实 LLM");
      if (data.steps) metaBits.push(`${data.steps} 步`);
      if (data.latency_ms) metaBits.push(`${Math.round(data.latency_ms)} ms`);
      if (data.prompt_version) metaBits.push(data.prompt_version);
      addMessage("assistant", data.answer || "（无回复）", {
        meta: metaBits.join(" · "),
        html: false,
      });
      if (data.llm_mode === "guardrail") {
        const last = $("#chat").lastElementChild;
        if (last) last.classList.add("system");
      }
      renderState(data);
      renderPlan(data);
      renderTrace(data);
      syncFormFromSession(data.session);
      if (data.plan) setTab("plan");
      else if (data.prediction) setTab("state");
      else if ((data.tool_trace || []).length) setTab("trace");
      loadLogs();
    } catch (err) {
      removeTyping();
      addMessage("assistant", "抱歉，请求失败：" + (err && err.message ? err.message : "未知错误"), { meta: "前端/服务端错误" });
    } finally {
      setBusy(false);
    }
  }

  // ---------------- form ----------------
  function taskRow(task = {}) {
    const div = document.createElement("div");
    div.className = "task-row";
    div.innerHTML = `
      <input class="t-title" type="text" placeholder="任务标题" value="${escapeHtml(task.title || "")}" />
      <input class="t-dur" type="number" min="5" max="240" placeholder="分钟" value="${task.duration_minutes ?? ""}" />
      <select class="t-prio" title="优先级">
        ${["high", "medium", "low"].map((v) => `<option value="${v}" ${task.priority === v ? "selected" : ""}>优先级${PRIORITY_LABEL[v]}</option>`).join("")}
      </select>
      <select class="t-energy" title="负荷">
        ${["high", "medium", "low"].map((v) => `<option value="${v}" ${task.energy_demand === v ? "selected" : ""}>${ENERGY_LABEL[v]}负荷</option>`).join("")}
      </select>
      <select class="t-window" title="偏好时段">
        ${[["any", "任意"], ["morning", "上午"], ["afternoon", "下午"], ["evening", "晚上"]].map(([v, l]) => `<option value="${v}" ${(task.preferred_window || "any") === v ? "selected" : ""}>${l}</option>`).join("")}
      </select>
      <button class="icon-btn remove-row" title="移除任务" type="button">×</button>`;
    return div;
  }

  function eventRow(ev = {}) {
    const div = document.createElement("div");
    div.className = "event-row";
    div.innerHTML = `
      <input class="e-title" type="text" placeholder="固定事件（如 组会/上课）" value="${escapeHtml(ev.title || "")}" />
      <input class="e-start" type="time" value="${escapeHtml(ev.start || "14:00")}" />
      <input class="e-end" type="time" value="${escapeHtml(ev.end || "15:00")}" />
      <button class="icon-btn remove-row" title="移除固定事件" type="button">×</button>`;
    return div;
  }

  function renderTaskRows(tasks) {
    const box = $("#taskRows");
    if (!box) return;
    box.innerHTML = "";
    (tasks || []).forEach((t) => box.appendChild(taskRow(t)));
    if (!tasks || !tasks.length) {
      const hint = document.createElement("div");
      hint.className = "muted small";
      hint.textContent = "暂无任务。点击“+ 添加任务”，或直接在聊天里说“写作业90分钟、跑步30分钟”。";
      box.appendChild(hint);
    }
  }

  function renderEventRows(events) {
    const box = $("#eventRows");
    if (!box) return;
    box.innerHTML = "";
    (events || []).forEach((e) => box.appendChild(eventRow(e)));
    if (!events || !events.length) {
      const hint = document.createElement("div");
      hint.className = "muted small";
      hint.textContent = "暂无固定安排。";
      box.appendChild(hint);
    }
  }

  function collectForm() {
    const tasks = $$("#taskRows .task-row").map((row) => {
      const title = $(".t-title", row).value.trim();
      if (!title) return null;
      const t = {
        title,
        priority: $(".t-prio", row).value,
        energy_demand: $(".t-energy", row).value,
        preferred_window: $(".t-window", row).value,
      };
      const dur = $(".t-dur", row).value;
      if (dur !== "" && !Number.isNaN(Number(dur))) t.duration_minutes = Number(dur);
      return t;
    }).filter(Boolean);
    const fixed = $$("#eventRows .event-row").map((row) => {
      const title = $(".e-title", row).value.trim();
      const start = $(".e-start", row).value;
      const end = $(".e-end", row).value;
      if (!title || !start || !end) return null;
      return { title, start, end, energy_demand: "medium" };
    }).filter(Boolean);
    const user_id = $("#userSelect").value;
    const current_date = $("#currentDateInput").value;
    const target_date = $("#targetDateInput").value;
    const city = $("#cityInput").value.trim() || "Charlottesville";
    const wake_time = $("#wakeInput").value || "07:30";
    const bedtime = $("#bedInput").value || "23:30";
    const availStart = $("#availStartInput").value;
    const availEnd = $("#availEndInput").value;
    const sleepHours = $("#sleepHoursInput").value;
    const energy = $("#energySelect").value;
    const healthSource = $("#healthSource").value || "dataset";
    const structured = {
      user_id,
      current_date,
      target_date,
      city,
      wake_time,
      bedtime,
      available_slots: availStart && availEnd ? [{ start: availStart, end: availEnd }] : [],
      tasks,
      fixed_events: fixed,
      preferences: { include_meals: $("#includeMeals").checked },
      health_source: healthSource,
    };
    if (healthSource === "manual") {
      const manual = {};
      if (sleepHours !== "" && !Number.isNaN(Number(sleepHours))) {
        manual.sleep_last_night_minutes = Math.round(Number(sleepHours) * 60);
        structured.sleep_minutes = manual.sleep_last_night_minutes;
      }
      const eff = $("#manualEfficiency").value;
      const hr = $("#manualRestingHr").value;
      const sp = $("#manualStepsPrev").value;
      const st = $("#manualStepsToday").value;
      if (eff !== "" && !Number.isNaN(Number(eff))) manual.sleep_efficiency = Number(eff);
      if (hr !== "" && !Number.isNaN(Number(hr))) manual.resting_hr = Number(hr);
      if (sp !== "" && !Number.isNaN(Number(sp))) manual.steps_prev_day_total = Number(sp);
      if (st !== "" && !Number.isNaN(Number(st))) manual.steps_today_until_T = Number(st);
      structured.manual_health = manual;
    } else if (healthSource === "health_app") {
      if (HEALTH_APP_RECORD && HEALTH_APP_RECORD.record_id) structured.health_app_record_id = HEALTH_APP_RECORD.record_id;
    } else if (sleepHours !== "" && !Number.isNaN(Number(sleepHours))) {
      structured.sleep_minutes = Math.round(Number(sleepHours) * 60);
    }
    if (energy) structured.current_energy = energy;
    return { user_id, current_date, target_date, structured };
  }

  function setHealthSourceUI() {
    const src = $("#healthSource")?.value || "dataset";
    $("#manualHealth")?.classList.toggle("hidden", src !== "manual");
    $("#healthAppBox")?.classList.toggle("hidden", src !== "health_app");
  }

  function renderHealthAppRecord(record, statusText) {
    const preview = $("#healthAppPreview");
    const status = $("#healthAppStatus");
    if (status) status.textContent = statusText || (record ? "已读取模拟健康App记录（Agent 会使用同一 record_id）" : "未读取；直接发送时 Agent 会自动随机读取。");
    if (!preview) return;
    if (!record || !record.record) {
      preview.innerHTML = "";
      return;
    }
    const r = record.record;
    preview.innerHTML = `<b>${escapeHtml(r.record_id)}</b>（${escapeHtml(r.date)}，模拟数据）<br/>`
      + `睡眠 ${r.sleep_minutes_asleep} 分钟 · 效率 ${r.sleep_efficiency}% · 静息心率 ${r.resting_hr} bpm · 昨日步数 ${r.steps_prev_day_total} · 今日9点前 ${r.steps_today_until_T}<br/>`
      + `HRV ${r.hrv_rmssd} ms · 活动 ${r.active_minutes_prev_day} 分钟 · 屏幕 ${r.screen_minutes_prev_day} 分钟（后三项仅展示）`;
  }

  async function readHealthApp() {
    const status = $("#healthAppStatus");
    if (status) status.textContent = "正在从 data/virtual_health/ 随机读取…";
    try {
      const data = await api("/api/health-app", {
        method: "POST",
        body: JSON.stringify({ user_id: $("#userSelect").value, target_date: $("#targetDateInput").value }),
      });
      HEALTH_APP_RECORD = data;
      renderHealthAppRecord(data);
    } catch (e) {
      HEALTH_APP_RECORD = null;
      renderHealthAppRecord(null, "读取失败：" + (e.message || e));
    }
  }

  function syncFormFromSession(session) {
    if (!session) return;
    if (Array.isArray(session.tasks)) renderTaskRows(session.tasks);
    if (Array.isArray(session.fixed_events)) renderEventRows(session.fixed_events);
    if (session.target_date) $("#targetDateInput").value = String(session.target_date).slice(0, 10);
    if (session.current_date) $("#currentDateInput").value = String(session.current_date).slice(0, 10);
    if (session.sleep_minutes !== undefined && session.sleep_minutes !== null) {
      $("#sleepHoursInput").value = (Number(session.sleep_minutes) / 60).toFixed(2).replace(/\.00$/, "");
    }
    if (session.current_energy !== undefined && session.current_energy !== null) {
      $("#energySelect").value = session.current_energy;
    }
    if (session.health_source) {
      $("#healthSource").value = session.health_source;
      setHealthSourceUI();
    }
    if (session.manual_health && typeof session.manual_health === "object") {
      const mh = session.manual_health;
      if (mh.sleep_last_night_minutes !== undefined && mh.sleep_last_night_minutes !== null) {
        $("#sleepHoursInput").value = (Number(mh.sleep_last_night_minutes) / 60).toFixed(2).replace(/\.00$/, "");
      }
      if (mh.sleep_efficiency !== undefined && mh.sleep_efficiency !== null) $("#manualEfficiency").value = mh.sleep_efficiency;
      if (mh.resting_hr !== undefined && mh.resting_hr !== null) $("#manualRestingHr").value = mh.resting_hr;
      if (mh.steps_prev_day_total !== undefined && mh.steps_prev_day_total !== null) $("#manualStepsPrev").value = mh.steps_prev_day_total;
      if (mh.steps_today_until_T !== undefined && mh.steps_today_until_T !== null) $("#manualStepsToday").value = mh.steps_today_until_T;
    }
    if (session.health_app_record) {
      HEALTH_APP_RECORD = session.health_app_record;
      renderHealthAppRecord(HEALTH_APP_RECORD, "已使用模拟健康App记录");
    }
  }

  function resetFormDefaults() {
    $("#currentDateInput").value = (META && META.defaults.current_date) || "2022-04-15";
    $("#targetDateInput").value = (META && META.defaults.target_date) || "2022-04-15";
    $("#cityInput").value = (META && META.defaults.city) || "Charlottesville";
    $("#wakeInput").value = (META && META.defaults.wake_time) || "07:30";
    $("#bedInput").value = (META && META.defaults.bedtime) || "23:30";
    $("#availStartInput").value = (META && META.defaults.available_start) || "08:00";
    $("#availEndInput").value = (META && META.defaults.available_end) || "22:00";
    $("#sleepHoursInput").value = "";
    $("#energySelect").value = "";
    $("#includeMeals").checked = true;
    $("#healthSource").value = "dataset";
    $("#manualEfficiency").value = "";
    $("#manualRestingHr").value = "";
    $("#manualStepsPrev").value = "";
    $("#manualStepsToday").value = "";
    HEALTH_APP_RECORD = null;
    renderHealthAppRecord(null, "未读取；直接发送时 Agent 会自动随机读取。");
    setHealthSourceUI();
    renderTaskRows(DEFAULT_TASKS);
    renderEventRows(DEFAULT_EVENTS);
  }

  // ---------------- result rendering ----------------
  function clearResults() {
    CURRENT_RESULT = null;
    $("#stateContent").classList.add("hidden");
    $("#stateEmpty").classList.remove("hidden");
    $("#planContent").classList.add("hidden");
    $("#planEmpty").classList.remove("hidden");
    $("#traceContent").classList.add("hidden");
    $("#traceEmpty").classList.remove("hidden");
  }

  function renderState(data) {
    const pred = data.prediction;
    const empty = $("#stateEmpty");
    const content = $("#stateContent");
    if (!pred || !pred.predictions) {
      empty.classList.remove("hidden");
      content.classList.add("hidden");
      return;
    }
    empty.classList.add("hidden");
    content.classList.remove("hidden");
    const meta = [];
    meta.push(`<span class="meta-item">目标日 <b>${escapeHtml(pred.target_date)}</b></span>`);
    meta.push(`<span class="meta-item">决策时点 <b>${escapeHtml(String(pred.decision_time || "09:00").slice(11, 16) || "09:00")}</b></span>`);
    meta.push(`<span class="meta-item">模型 <b>${escapeHtml(pred.model_version || "—")}</b></span>`);
    meta.push(`<span class="meta-item">整体置信度 <b>${escapeHtml(pred.overall_confidence || "—")}</b></span>`);
    meta.push(`<span class="meta-item">数据完整度 <b>${fmtNum(pred.data_completeness)}</b></span>`);
    if (pred.prediction_id) meta.push(`<span class="meta-item">ID <b>${escapeHtml(pred.prediction_id)}</b></span>`);
    $("#stateMeta").innerHTML = meta.join("");

    const order = ["sleep_quality", "physical_energy", "cognitive_energy"];
    $("#stateCards").innerHTML = order.map((k) => {
      const p = pred.predictions[k];
      if (!p) return "";
      const score = Number(p.score);
      const width = Math.max(0, Math.min(100, (score / 5) * 100));
      const conf = p.confidence || "low";
      return `<div class="state-card ${TARGET_CLASS[k]}">
        <h4>${TARGET_LABEL[k]} <span class="conf ${conf}">${conf}</span></h4>
        <div class="score">${fmtNum(score)}<small>/5</small></div>
        <div class="interval">80% 区间 ${fmtNum(p.interval?.[0])} – ${fmtNum(p.interval?.[1])}</div>
        <div class="bar"><i style="width:${width}%"></i></div>
      </div>`;
    }).join("");

    const factors = pred.top_factor_labels || pred.top_factors || [];
    $("#factorsBox").innerHTML = factors.length
      ? factors.map((f) => `<span class="tag">${escapeHtml(f)}</span>`).join("") + `<div class="muted small" style="margin-top:5px">关联因素，不是因果结论；来自模型全局重要性/线性贡献。</div>`
      : "暂无因素信息";

    const warnings = pred.warnings || [];
    const missing = pred.missing_features || [];
    let unc = "";
    if (warnings.length) unc += warnings.map((w) => `<div class="tag warn" style="display:block;margin:3px 0">${escapeHtml(w)}</div>`).join("");
    if (missing.length) unc += `<div class="small" style="margin-top:5px">缺失特征：${missing.map((m) => `<code>${escapeHtml(m)}</code>`).join(" ")}</div>`;
    if (!unc) unc = "未报告明显缺失；置信度仍受日级模型本身限制。";
    $("#uncertaintyBox").innerHTML = unc;

    const ds = pred.data_sources || {};
    const src = [];
    if (ds.model) src.push(`模型：${ds.model}`);
    if (ds.history) src.push(`历史：${ds.history}`);
    if (ds.health) src.push(`生理数据：${ds.health}`);
    if (ds.weather || pred.weather_source) src.push(`天气：${ds.weather || pred.weather_source}`);
    if (ds.events) src.push(`事件：${ds.events}`);
    if (pred.weather_ref) src.push(`weather_ref：${pred.weather_ref}`);
    src.push(pred.note || "状态为日级估计，不是医学诊断。");
    $("#sourcesBox").innerHTML = src.map((s) => `<div>${escapeHtml(s)}</div>`).join("");

    const hc = $("#healthDataCard");
    const hb = $("#healthDataBox");
    if (hc && hb) {
      const ha = data.health_app;
      if (ha && ha.record) {
        const r = ha.record;
        hb.innerHTML = `<b>模拟健康App读取</b>（非真实数据，不用于训练）<br/>`
          + `记录 <code>${escapeHtml(r.record_id)}</code> · ${escapeHtml(r.date)}<br/>`
          + `睡眠 ${r.sleep_minutes_asleep} 分钟 · 效率 ${r.sleep_efficiency}% · 静息心率 ${r.resting_hr} bpm · 昨日步数 ${r.steps_prev_day_total} · 今日9点前 ${r.steps_today_until_T}`;
        hc.classList.remove("hidden");
      } else if (pred.health_source === "manual" && data.session && data.session.manual_health) {
        const m = data.session.manual_health;
        const bits = [];
        if (m.sleep_last_night_minutes != null) bits.push(`睡眠 ${m.sleep_last_night_minutes} 分钟`);
        if (m.sleep_efficiency != null) bits.push(`效率 ${m.sleep_efficiency}%`);
        if (m.resting_hr != null) bits.push(`静息心率 ${m.resting_hr} bpm`);
        if (m.steps_prev_day_total != null) bits.push(`昨日步数 ${m.steps_prev_day_total}`);
        if (m.steps_today_until_T != null) bits.push(`今日9点前 ${m.steps_today_until_T}`);
        hb.innerHTML = `<b>手动输入</b>（source=manual）<br/>${escapeHtml(bits.join(" · ") || "未提供数值")}`;
        hc.classList.remove("hidden");
      } else {
        hc.classList.add("hidden");
      }
    }
  }

  function renderPlan(data) {
    const plan = data.plan;
    const empty = $("#planEmpty");
    const content = $("#planContent");
    if (!plan || !Array.isArray(plan.schedule)) {
      empty.classList.remove("hidden");
      content.classList.add("hidden");
      return;
    }
    empty.classList.add("hidden");
    content.classList.remove("hidden");
    const st = plan.state_used || {};
    const meta = [];
    meta.push(`<span class="meta-item">目标日 <b>${escapeHtml(plan.target_date)}</b></span>`);
    meta.push(`<span class="meta-item">状态来源 <b>${escapeHtml(st.source || "—")}</b></span>`);
    if (st.source === "current_energy") meta.push(`<span class="meta-item">当前主观状态 <b>${escapeHtml(st.current_energy || "—")}</b></span>`);
    meta.push(`<span class="meta-item">已排任务 <b>${plan.totals?.scheduled_task_minutes ?? 0} 分钟</b></span>`);
    meta.push(`<span class="meta-item">剩余机动 <b>${plan.totals?.free_minutes ?? 0} 分钟</b></span>`);
    if (plan.totals?.unscheduled_count) meta.push(`<span class="meta-item" style="color:#9a3412">未排入 <b>${plan.totals.unscheduled_count}</b></span>`);
    $("#planMeta").innerHTML = meta.join("");

    $("#planTimeline").innerHTML = plan.schedule.map((b) => {
      const cls = b.type === "task" && b.priority === "high" ? "task high" : b.type;
      const sub = [];
      if (b.type === "task") {
        sub.push(`${ENERGY_LABEL[b.energy_demand] || "中"}负荷`);
        sub.push(`优先级${PRIORITY_LABEL[b.priority] || "中"}`);
        if (b.duration_minutes) sub.push(`${b.duration_minutes}分钟`);
      }
      if (b.reason) sub.push(b.reason);
      if (b.warning) sub.push("⚠ " + b.warning);
      return `<div class="tl-row ${escapeHtml(cls)}">
        <div class="tl-time"><b>${escapeHtml(b.start)}</b>${escapeHtml(b.end)}</div>
        <div class="tl-dot"></div>
        <div class="tl-block">
          <div class="t">${escapeHtml(b.title)} <span class="tag ${b.type === "task" ? "" : "ok"}">${escapeHtml(TYPE_LABEL[b.type] || b.type)}</span></div>
          <div class="sub">${escapeHtml(sub.join(" · "))}</div>
        </div>
      </div>`;
    }).join("") || '<div class="muted">没有可展示的时间块。</div>';

    let warnHtml = "";
    if ((plan.unscheduled || []).length) {
      warnHtml += plan.unscheduled.map((u) => `<div class="unscheduled-item"><b>未排入：${escapeHtml(u.title)}</b>（${u.duration_minutes}分钟）<br/>${escapeHtml(u.reason)}</div>`).join("");
    }
    if ((plan.warnings || []).length) {
      warnHtml += plan.warnings.map((w) => `<div class="tag warn" style="display:block;margin:3px 0">${escapeHtml(w)}</div>`).join("");
    }
    if ((plan.conflicts || []).length) {
      warnHtml += plan.conflicts.map((c) => `<div class="tag danger" style="display:block;margin:3px 0">冲突：${escapeHtml(c)}</div>`).join("");
    }
    $("#planWarnings").innerHTML = warnHtml || "没有未排入任务或冲突。";

    const alts = plan.alternatives || [];
    $("#planAlternatives").innerHTML = alts.length
      ? alts.map((a) => `<div class="small" style="margin:3px 0">• ${escapeHtml(a)}</div>`).join("")
      : "暂无备选。";
  }

  function renderTrace(data) {
    const trace = data.tool_trace || [];
    const empty = $("#traceEmpty");
    const content = $("#traceContent");
    if (!trace.length) {
      empty.classList.remove("hidden");
      content.classList.add("hidden");
      return;
    }
    empty.classList.add("hidden");
    content.classList.remove("hidden");
    const g = data.guardrails || {};
    const flags = [];
    if (g.blocked) flags.push("输入被安全拦截");
    if ((g.injection_hits || []).length) flags.push("注入命中：" + g.injection_hits.join(", "));
    if ((g.tool_injection_flags || []).length) flags.push("工具文本注入已过滤：" + g.tool_injection_flags.join(", "));
    if (g.pii_redacted && Object.keys(g.pii_redacted).length) flags.push("PII 已脱敏：" + Object.keys(g.pii_redacted).join(", "));
    if ((g.output_flags || []).length) flags.push("输出检查：" + g.output_flags.join(", "));
    $("#guardBox").innerHTML = flags.length
      ? flags.map((f) => `<span class="tag ${g.blocked ? "danger" : "warn"}">${escapeHtml(f)}</span>`).join("")
      : `<span class="tag ok">输入/输出检查通过</span><span class="tag">白名单工具</span><span class="tag">日志已记录</span>`;

    $("#traceList").innerHTML = trace.map((t, i) => {
      const ok = t.success;
      const args = JSON.stringify(t.arguments || {}, null, 2);
      const output = JSON.stringify(t.output ?? {}, null, 2);
      return `<div class="trace-item">
        <div class="trace-head">
          <span class="trace-step">#${i + 1} · step ${t.step}</span>
          <span class="trace-tool">${escapeHtml(t.tool)}</span>
          <span class="tag ${ok ? "ok" : "danger"}">${ok ? "成功" : "失败"}</span>
          <span class="tag">${t.latency_ms ?? "—"} ms</span>
          ${t.attempts > 1 ? `<span class="tag warn">重试 ${t.attempts - 1} 次</span>` : ""}
        </div>
        <div class="trace-args">${escapeHtml(args)}</div>
        <div class="trace-summary">${escapeHtml(t.output_summary || (t.error ? "错误：" + t.error : ""))}</div>
        <details><summary>查看完整工具输出</summary><pre>${escapeHtml(output)}</pre></details>
      </div>`;
    }).join("");
  }

  // ---------------- logs / model ----------------
  async function loadLogs() {
    try {
      const data = await api("/api/logs?limit=80");
      const toolBox = $("#toolLogs");
      const eventBox = $("#eventLogs");
      if (toolBox) {
        const rows = (data.tool_calls || []).slice().reverse();
        toolBox.innerHTML = rows.length ? rows.map((l) => `
          <div class="log-entry">
            <div class="row1"><b>${escapeHtml(l.tool_name)}</b><span class="ts">${escapeHtml(shortTs(l.timestamp))}</span></div>
            <div class="sum"><span class="tag ${l.success ? "ok" : "danger"}">${l.success ? "成功" : "失败"}</span> ${l.latency_ms ?? "—"} ms · ${escapeHtml((l.user_input || "").slice(0, 36))}</div>
            <div class="sum">${escapeHtml((l.output_summary || "").slice(0, 160))}</div>
            <details><summary>参数</summary><pre>${escapeHtml(JSON.stringify(l.arguments || {}, null, 2))}</pre></details>
          </div>`).join("") : "暂无工具日志。";
      }
      if (eventBox) {
        const rows = (data.events || []).slice().reverse();
        eventBox.innerHTML = rows.length ? rows.map((e) => `
          <div class="log-entry">
            <div class="row1"><b>${escapeHtml(e.event_type)}</b><span class="ts">${escapeHtml(shortTs(e.timestamp))}</span></div>
            <div class="sum"><span class="tag ${e.success ? "ok" : "danger"}">${e.success ? "ok" : "fail"}</span> ${escapeHtml(JSON.stringify(e.detail || {}).slice(0, 160))}</div>
            <div class="sum">${escapeHtml((e.user_input || "").slice(0, 80))}</div>
          </div>`).join("") : "暂无事件日志。";
      }
    } catch (e) {
      const box = $("#toolLogs");
      if (box) box.textContent = "日志加载失败：" + e.message;
    }
  }

  function renderModel() {
    const box = $("#modelContent");
    if (!box || !META) return;
    const model = META.model || {};
    if (model.error) {
      box.innerHTML = `<div class="model-note"><b>模型尚未就绪</b><br/>${escapeHtml(model.error)}<br/>请点击右上角“设置 / API”拉取模型包（或运行 <code>python scripts/fetch_model.py</code>）。</div>`;
      return;
    }
    const sm = model.selected_models || {};
    const order = ["sleep_quality", "physical_energy", "cognitive_energy"];
    const rows = order.map((k) => {
      const s = sm[k];
      if (!s) return "";
      const test = s.known_user_test || {};
      const base = (s.baselines_known_user_test || {}).personal_7d_median || {};
      const cold = s.new_user_cold_start || {};
      const warm = s.new_user_with_history || {};
      return `<tr>
        <td><b>${TARGET_LABEL[k]}</b></td>
        <td>${escapeHtml(s.type || "—")}</td>
        <td>${fmtNum(test.per_person_mae, 3)}</td>
        <td>${fmtNum(base.per_person_mae, 3)}</td>
        <td>${pct(test.hit_pm1)}</td>
        <td>${pct(test.interval_coverage)}</td>
        <td>${fmtNum(warm.per_person_mae, 3)}</td>
        <td>${fmtNum(cold.per_person_mae, 3)}</td>
      </tr>`;
    }).join("");
    const limitations = model.limitations || [];
    box.innerHTML = `
      <h3>模型与边界</h3>
      <div class="model-note">
        <b>${escapeHtml(model.name || "大学生日级状态预测模型")}</b> · ${escapeHtml(model.version || "")} · ${model.feature_count || "—"} 个特征。
        路线一：手写岭回归 + 手写直方图梯度提升树（numpy only；未调用 sklearn 等算法包）；三项状态分开建模，预测时点固定 09:00。
        模型选择：验证集按人平均 MAE；GBDT/hybrid 需比岭回归好 0.005 以上；纯个人基线不替换 ML 模型；冷启动用全局中位数；测试集只评估一次。
      </div>
      <table class="model-table">
        <thead><tr>
          <th>目标</th><th>选中模型</th><th>测试 ppMAE</th><th>个人基线 ppMAE</th><th>±1命中</th><th>80%覆盖</th><th>新用户(有历史)</th><th>冷启动</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <div class="model-note">
        <b>如何读这张表：</b>ppMAE 是先对每个人算 MAE 再对人平均（越低越好）；个人基线 = 该用户近 7 日自评中位数。
        测试集是“已知用户时间外推”（known-user test）；新用户测试的 20% 参与者从未参与训练/调参。
        睡眠质量模型在测试集上不如个人 7 日中位数（见上表），这是如实报告的局限；系统仍把模型作为工具真实调用（睡眠/体力为 85% GBDT + 15% 个人 14 日基线混合，认知为 GBDT），并在低置信度/高缺失时提示不确定性。
        冷启动（无个人历史）使用训练集全局中位数（sleep 4.0 / physical 3.0 / cognitive 3.0）作为 population prior，不是个性化预测；新用户接入初期应降低对预测的依赖。
      </div>
      <h4>数据与切分</h4>
      <div class="model-note">
        ${escapeHtml(model.data?.source || "Human Rhythms Dataset")}；标签为每日问卷 Q2/Q3/Q4 自评（1–5）。
        20% 参与者留作新用户测试；其余按日期 70/15/15 切 train/validation/known-user test；不随机打乱人日；新用户行不参与拟合/调参。
      </div>
      <h4>防泄漏控制</h4>
      <div class="model-note leak-list">
        • 目标日 D 的问卷 Q2–Q9 绝不作为特征；问卷特征全部来自 D 之前（shift/rolling 左闭）。
        • 只使用 D 日 09:00 前结束的主睡眠；D 日步数只统计 09:00 前；D-1 日步数/心率用于前一日特征。
        • 天气只用 D-1 日级 + D 09:00 小时；不使用 D 全天汇总或未来天气。
        • 校园事件可提前获知；疫情指标只使用 D-1 与截至 D-1 的 7 日均值。
        • 用户反馈不覆盖原预测；save_feedback 单独留痕；不做在线重训。
      </div>
      <h4>已知局限</h4>
      <div class="model-note"><ul>${limitations.map((x) => `<li>${escapeHtml(x)}</li>`).join("") || "<li>见 README。</li>"}</ul></div>
      <h4>运行模式</h4>
      <div class="model-note">
        当前 LLM：<b>${escapeHtml(META.llm_mode)}</b>。${escapeHtml(META.llm_hint || "")}
        真实 LLM 通过 OpenAI-compatible function calling 调用同一组 9 个白名单工具；无有效 Key 时使用确定性 MockLLM（同一工具协议、同一日志/评估入口）。
      </div>`;
  }

  // ---------------- deployment / setup ----------------
  function setupMsg(text, cls = "") {
    const el = $("#setupMsg");
    if (!el) return;
    el.textContent = text || "";
    el.className = "setup-msg " + cls;
  }

  function currentProviderPreset() {
    const id = $("#setupProvider")?.value || "auto";
    return (SETUP?.providers || []).find((p) => p.id === id) || { id, needs_key: false, base_url: "", model: "", note: "" };
  }

  function applyProviderPreset() {
    if (!SETUP) return;
    const p = currentProviderPreset();
    const base = $("#setupBaseUrl");
    const model = $("#setupModel");
    const key = $("#setupApiKey");
    if (base) { base.value = p.base_url || ""; base.disabled = !p.needs_key; }
    if (model) { model.value = p.model || ""; model.disabled = !p.needs_key; }
    if (key) {
      key.disabled = !p.needs_key;
      key.placeholder = p.needs_key ? "输入 API Key（不回显）" : "当前方式不需要填写 Key";
    }
    const note = $("#setupProviderNote");
    if (note) note.textContent = p.note || "";
  }

  function renderSetup() {
    if (!SETUP) return;
    const m = SETUP.model || {};
    const llm = SETUP.llm || {};
    const env = SETUP.env || {};
    const ms = $("#setupModelStatus");
    if (ms) {
      if (m.model_ready) {
        ms.className = "setup-status ok";
        ms.innerHTML = `✅ 模型就绪：<b>${escapeHtml(m.model_version || "state_model")}</b> · ${escapeHtml(m.model_path || "models/state_model.joblib")}<br/>数据：${m.data_ready ? "已就绪" : "缺失"} · 模拟健康App：${m.virtual_health_ready ? "已就绪" : "缺失"} · 工具清单：${m.tools_manifest ? "已生成" : "待生成"}`;
      } else {
        ms.className = "setup-status warn";
        ms.innerHTML = `⚠️ 模型未就绪，缺少：${escapeHtml((m.model_missing || []).join(", ") || "模型文件")}<br/>点击下方按钮从本地 <code>dist/</code> 或 GitHub Release 拉取。`;
      }
    }
    const ls = $("#setupLlmStatus");
    if (ls) {
      const isMock = !!llm.is_mock;
      ls.className = "setup-status " + (isMock ? "warn" : "ok");
      ls.innerHTML = isMock
        ? `⚠️ 当前：<b>MockLLM</b>（离线演示；不调用外部 API）<br/>可在下方配置真实 LLM；无有效 Key 时会自动回退。`
        : `✅ 当前：<b>${escapeHtml(llm.model || llm.mode || "真实 LLM")}</b><br/>${escapeHtml(llm.base_url || "")} · 模式 <code>${escapeHtml(llm.mode || "")}</code>`;
    }
    const hostBox = $("#setupHostApis");
    if (hostBox) {
      const rows = SETUP.host_apis || [];
      hostBox.innerHTML = rows.length
        ? rows.map((c) => `<div class="host-api-row"><span class="tag ${c.valid ? "ok" : "bad"}">${c.valid ? "VALID" : "invalid"}</span><b>${escapeHtml(c.name)}</b><span>${escapeHtml(c.source || "")}</span><span>${escapeHtml(c.masked || "")}</span><span>${escapeHtml((c.base_url || "") + " / " + (c.model || ""))}</span></div>`).join("")
        : `<div class="muted small">未发现主机 API Key（环境变量 / .env / DSH 凭据）。可在下方填写。</div>`;
    }
    const sel = $("#setupProvider");
    if (sel) {
      const current = sel.value;
      const providers = SETUP.providers || [];
      if (!sel.options.length) {
        sel.innerHTML = providers.map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.label)}</option>`).join("");
      }
      if (current) sel.value = current;
      else {
        const prefer = env.provider === "mock" ? "mock" : "auto";
        sel.value = providers.some((p) => p.id === prefer) ? prefer : "auto";
      }
      applyProviderPreset();
    }
    const ready = $("#setupReadyStatus");
    if (ready) {
      const ok = !!m.model_ready && !!m.data_ready;
      ready.className = "setup-status " + (ok ? "ok" : "warn");
      ready.innerHTML = ok
        ? `✅ 模型/数据就绪${llm.is_mock ? "；当前为 MockLLM（可继续使用或配置 API）" : "；真实 LLM 可用"}。`
        : "⚠️ 模型/数据未就绪；请先完成第 1 步。";
    }
    const banner = $("#setupBanner");
    const btxt = $("#setupBannerText");
    if (banner && btxt) {
      if (!m.model_ready) {
        banner.classList.remove("hidden");
        btxt.textContent = "模型尚未就绪：点击“去配置”拉取模型包，然后开始使用。";
      } else if (llm.is_mock && env.provider !== "mock") {
        banner.classList.remove("hidden");
        btxt.textContent = "当前使用 MockLLM（离线演示）。点击“去配置”填写 API Key，即可切换真实 LLM。";
      } else if (llm.is_mock) {
        banner.classList.remove("hidden");
        btxt.textContent = "当前为 MockLLM（你选择了离线演示）。可在“设置 / API”中切换真实 LLM。";
      } else {
        banner.classList.add("hidden");
      }
    }
  }

  async function refreshMeta() {
    META = await api("/api/meta");
    USERS = META.users || USERS;
    setMode(META.llm_mode);
    const mp = $("#modelPill");
    if (mp) mp.textContent = "model " + ((META.model && META.model.version) || "…");
    renderModel();
  }

  async function loadSetup(showIfNeeded = true) {
    try {
      SETUP = await api("/api/setup");
      renderSetup();
      if (showIfNeeded && !SETUP_DISMISSED && (SETUP.setup_required || (SETUP.llm && SETUP.llm.is_mock && SETUP.env && SETUP.env.provider !== "mock"))) {
        openSetup();
      }
    } catch (e) {
      setupMsg("读取部署状态失败：" + e.message, "err");
    }
  }

  function openSetup() {
    const modal = $("#setupModal");
    if (!modal) return;
    modal.classList.remove("hidden");
    document.body.style.overflow = "hidden";
    if (!SETUP) loadSetup(false);
    else renderSetup();
  }

  function closeSetup() {
    const modal = $("#setupModal");
    if (!modal) return;
    modal.classList.add("hidden");
    document.body.style.overflow = "";
    SETUP_DISMISSED = true;
  }

  async function fetchModel() {
    const btn = $("#fetchModelBtn");
    if (btn) { btn.disabled = true; btn.textContent = "检查/拉取中…"; }
    setupMsg("正在检查模型包（本地 dist/ 或 GitHub Release）…");
    try {
      const res = await api("/api/setup/fetch-model", { method: "POST", body: JSON.stringify({ force: false }) });
      SETUP = res.setup || SETUP;
      renderSetup();
      setupMsg(res.message || "模型已就绪。", "ok");
      await refreshMeta();
      if (res.result && !res.result.skipped) {
        setupMsg("模型包已拉取，正在刷新页面…", "ok");
        setTimeout(() => window.location.reload(), 900);
      }
    } catch (e) {
      setupMsg("拉取失败：" + e.message, "err");
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = "检查 / 拉取模型包"; }
    }
  }

  async function saveApi(provider) {
    const p = (SETUP?.providers || []).find((x) => x.id === provider) || { needs_key: false };
    const key = $("#setupApiKey")?.value || "";
    const base = $("#setupBaseUrl")?.value || "";
    const model = $("#setupModel")?.value || "";
    const btns = ["#saveApiBtn", "#autoApiBtn", "#mockApiBtn"].map((s) => $(s)).filter(Boolean);
    btns.forEach((b) => { b.disabled = true; });
    setupMsg(provider === "mock" ? "正在切换 MockLLM…" : "正在验证 API Key（可能需几秒）…");
    try {
      const res = await api("/api/setup/api", {
        method: "POST",
        body: JSON.stringify({ provider, api_key: key, base_url: base, model }),
      });
      SETUP = res.setup || SETUP;
      renderSetup();
      setupMsg(res.message || "已保存。", "ok");
      await refreshMeta();
      if ($("#setupApiKey")) $("#setupApiKey").value = "";
      if (!(SETUP.llm && SETUP.llm.is_mock) && provider !== "mock") {
        setTimeout(() => closeSetup(), 700);
      }
    } catch (e) {
      setupMsg("保存失败：" + e.message, "err");
    } finally {
      btns.forEach((b) => { b.disabled = false; });
    }
  }

  // ---------------- session / init ----------------
  async function newSession(keepUser = true) {
    try {
      const data = await api("/api/reset", { method: "POST", body: "{}" });
      SESSION = data.session_id;
    } catch (e) {
      SESSION = "sess_local_" + Date.now();
    }
    updateSessionPill();
    $("#chat").innerHTML = "";
    clearResults();
    welcome();
  }

  async function init() {
    META = await api("/api/meta");
    USERS = META.users || [];
    const sel = $("#userSelect");
    sel.innerHTML = USERS.map((u) => `<option value="${escapeHtml(u.user_id)}">${escapeHtml(u.user_id)} · ${escapeHtml(u.min_date)} ~ ${escapeHtml(u.max_date)} · ${u.n_days} 天</option>`).join("");
    const defaults = META.defaults || {};
    sel.value = defaults.user_id || (USERS[0] && USERS[0].user_id) || "a48";
    resetFormDefaults();
    setMode(META.llm_mode);
    $("#modelPill").textContent = "model " + (META.model?.version || "…");
    renderModel();
    renderTaskRows(DEFAULT_TASKS);
    renderEventRows(DEFAULT_EVENTS);

    // quick prompts
    const quick = $("#quickRow");
    quick.innerHTML = "";
    (META.examples || []).forEach((ex) => {
      const b = document.createElement("button");
      b.className = "chip";
      b.type = "button";
      b.textContent = ex;
      b.addEventListener("click", () => sendMessage(ex));
      quick.appendChild(b);
    });
    const extraChips = [
      {
        label: "模拟健康App读取并预测",
        run: () => {
          $("#healthSource").value = "health_app";
          setHealthSourceUI();
          sendMessage("模拟读取健康App数据，预测今天的状态");
        },
      },
      {
        label: "手动生理数据预测（示例）",
        run: () => {
          $("#healthSource").value = "manual";
          $("#sleepHoursInput").value = "7";
          $("#manualEfficiency").value = "92";
          $("#manualRestingHr").value = "58";
          $("#manualStepsPrev").value = "9000";
          $("#manualStepsToday").value = "500";
          setHealthSourceUI();
          sendMessage("用手动输入的生理数据预测今天的状态");
        },
      },
    ];
    extraChips.forEach((c) => {
      const b = document.createElement("button");
      b.className = "chip";
      b.type = "button";
      b.textContent = c.label;
      b.addEventListener("click", c.run);
      quick.appendChild(b);
    });

    // health source UI
    $("#healthSource").addEventListener("change", () => {
      setHealthSourceUI();
      if ($("#healthSource").value !== "health_app") {
        HEALTH_APP_RECORD = null;
        renderHealthAppRecord(null);
      }
    });
    $("#readHealthAppBtn").addEventListener("click", readHealthApp);
    ["#userSelect", "#targetDateInput", "#currentDateInput"].forEach((sel) => {
      const el = $(sel);
      if (el) el.addEventListener("change", () => {
        HEALTH_APP_RECORD = null;
        renderHealthAppRecord(null);
      });
    });

    // events
    $("#sendBtn").addEventListener("click", () => sendMessage($("#messageInput").value));
    $("#messageInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage($("#messageInput").value);
      }
    });
    $("#addTaskBtn").addEventListener("click", () => {
      const box = $("#taskRows");
      const hint = box.querySelector(".muted");
      if (hint) hint.remove();
      box.appendChild(taskRow({ priority: "medium", energy_demand: "medium", preferred_window: "any" }));
    });
    $("#addEventBtn").addEventListener("click", () => {
      const box = $("#eventRows");
      const hint = box.querySelector(".muted");
      if (hint) hint.remove();
      box.appendChild(eventRow({ start: "14:00", end: "15:00" }));
    });
    $("#taskRows").addEventListener("click", (e) => {
      if (e.target.closest(".remove-row")) {
        const row = e.target.closest(".task-row");
        if (row) row.remove();
        if (!$("#taskRows").children.length) renderTaskRows([]);
      }
    });
    $("#eventRows").addEventListener("click", (e) => {
      if (e.target.closest(".remove-row")) {
        const row = e.target.closest(".event-row");
        if (row) row.remove();
        if (!$("#eventRows").children.length) renderEventRows([]);
      }
    });
    $("#resetBtn").addEventListener("click", async () => {
      resetFormDefaults();
      await newSession(true);
      setTab("state");
    });
    $("#toggleFormBtn").addEventListener("click", () => {
      const body = $("#formBody");
      const hidden = body.classList.toggle("hidden");
      $("#toggleFormBtn").textContent = hidden ? "展开" : "收起";
    });
    $$(".tab").forEach((t) => t.addEventListener("click", () => setTab(t.dataset.tab)));
    $("#refreshLogsBtn").addEventListener("click", loadLogs);
    $("#userSelect").addEventListener("change", async () => {
      const u = USERS.find((x) => x.user_id === $("#userSelect").value);
      if (u) {
        $("#currentDateInput").value = u.suggested_date;
        $("#targetDateInput").value = u.suggested_date;
      }
      renderTaskRows(DEFAULT_TASKS);
      renderEventRows(DEFAULT_EVENTS);
      $("#sleepHoursInput").value = "";
      $("#energySelect").value = "";
      $("#manualEfficiency").value = "";
      $("#manualRestingHr").value = "";
      $("#manualStepsPrev").value = "";
      $("#manualStepsToday").value = "";
      HEALTH_APP_RECORD = null;
      renderHealthAppRecord(null);
      await newSession(true);
      setTab("state");
    });

    // deployment / setup panel
    $("#setupBtn").addEventListener("click", openSetup);
    $("#setupBannerBtn").addEventListener("click", openSetup);
    $("#setupClose").addEventListener("click", closeSetup);
    $("#setupDoneBtn").addEventListener("click", closeSetup);
    $("#setupModal").addEventListener("click", (e) => { if (e.target.id === "setupModal") closeSetup(); });
    $("#setupProvider").addEventListener("change", applyProviderPreset);
    $("#fetchModelBtn").addEventListener("click", fetchModel);
    $("#saveApiBtn").addEventListener("click", () => saveApi($("#setupProvider").value));
    $("#autoApiBtn").addEventListener("click", () => saveApi("auto"));
    $("#mockApiBtn").addEventListener("click", () => saveApi("mock"));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !$("#setupModal").classList.contains("hidden")) closeSetup();
    });

    try { await newSession(true); } catch (e) { /* model may not be ready yet */ }
    try { await loadLogs(); } catch (e) { /* logs are optional before model is ready */ }
    await loadSetup();
  }

  document.addEventListener("DOMContentLoaded", () => {
    init().catch((e) => {
      const chat = $("#chat");
      if (chat) chat.innerHTML = `<div class="msg system"><div class="avatar">!</div><div class="bubble">初始化失败：${escapeHtml(e.message || e)}<br/>请确认已启动 <code>python app.py</code> 且模型/数据文件存在。</div></div>`;
    });
  });
})();
