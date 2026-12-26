"""Generate the standalone offline experiment dashboard.

The dashboard is a single self-contained HTML file with embedded JSON data.
It lets the user inspect candidates/hyperparameters, recompute validation
ppMAE for arbitrary hybrid weights and cold-start constants (using embedded
per-row validation predictions), generate a config + PowerShell command for a
new training run, and load a run's ``metrics.json`` for comparison.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>大学生日级状态预测 · 实验与模型选择面板</title>
<style>
:root{
  --bg:#f5f7fb; --card:#ffffff; --ink:#172033; --muted:#64748b; --line:#e2e8f0;
  --brand:#2b6cb0; --brand2:#2f855a; --warn:#b7791f; --bad:#c53030; --good:#2f855a;
  --soft:#eef4fb;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif;line-height:1.55}
header{background:linear-gradient(135deg,#1a365d,#2b6cb0 60%,#2f855a);color:#fff;padding:30px 0 26px}
header h1{margin:0 0 6px;font-size:26px;letter-spacing:.3px}
header .sub{margin:0;opacity:.9;font-size:14px}
.pills{margin-top:14px;display:flex;flex-wrap:wrap;gap:8px}
.pill{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.28);border-radius:999px;padding:3px 10px;font-size:12px}
.wrap{max-width:1240px;margin:0 auto;padding:0 22px}
main{padding:22px 0 50px}
section{margin:22px 0}
h2{font-size:19px;margin:0 0 10px;display:flex;align-items:center;gap:8px}
h3{font-size:16px;margin:0 0 8px}
h4{font-size:14px;margin:0 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.card + .card{margin-top:12px}
.grid-2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.grid-3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
@media(max-width:900px){.grid-2,.grid-3{grid-template-columns:1fr}}
.muted{color:var(--muted)}
.small{font-size:12px}
.tiny{font-size:11px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#f8fafc;color:#334155;font-weight:600;white-space:nowrap}
tr.selected td{background:#f0fff4}
tr.dim td{color:#64748b}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:10px;background:#fff}
.table-wrap table{min-width:760px}
.badge{display:inline-block;border-radius:999px;padding:2px 9px;font-size:11px;font-weight:600;border:1px solid transparent;white-space:nowrap}
.badge.good{background:#f0fff4;color:#276749;border-color:#9ae6b4}
.badge.warn{background:#fffaf0;color:#975a16;border-color:#fbd38d}
.badge.bad{background:#fff5f5;color:#9b2c2c;border-color:#feb2b2}
.badge.neutral{background:#f1f5f9;color:#475569;border-color:#e2e8f0}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.tab{border:1px solid var(--line);background:#fff;border-radius:999px;padding:7px 16px;cursor:pointer;font-size:13px;color:#334155}
.tab.active{background:var(--brand);border-color:var(--brand);color:#fff}
.kpi{display:flex;flex-direction:column;gap:2px}
.kpi .big{font-size:28px;font-weight:700;line-height:1.1}
.kpi .label{font-size:12px;color:var(--muted)}
.kpi .sub{font-size:12px;color:var(--muted)}
.stat-row{display:flex;justify-content:space-between;gap:8px;font-size:12px;padding:3px 0;border-bottom:1px dashed #eef2f7}
.stat-row:last-child{border-bottom:0}
.stat-row b{font-variant-numeric:tabular-nums}
.slider-row{display:flex;align-items:center;gap:10px;margin:8px 0 4px}
input[type=range]{flex:1;accent-color:var(--brand)}
input[type=number],input[type=text],select{border:1px solid var(--line);border-radius:7px;padding:5px 8px;font-size:13px;background:#fff;color:var(--ink)}
input[type=text]{width:100%}
input[type=number]{width:92px}
label.field{display:flex;flex-direction:column;gap:3px;font-size:12px;color:var(--muted)}
.form-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
@media(max-width:900px){.form-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.check{display:flex;align-items:flex-start;gap:6px;font-size:12px;padding:3px 0}
.check input{margin-top:3px}
.code{background:#0f172a;color:#e2e8f0;padding:12px 14px;border-radius:9px;overflow:auto;font-size:12px;line-height:1.5;white-space:pre;max-height:420px}
code{background:#f1f5f9;border-radius:4px;padding:1px 5px;font-size:12px}
.btn{border:1px solid var(--brand);background:var(--brand);color:#fff;border-radius:8px;padding:7px 14px;font-size:13px;cursor:pointer}
.btn:hover{filter:brightness(.95)}
.btn.ghost{background:#fff;color:var(--brand)}
.btn.warn{background:#fff;color:var(--warn);border-color:#fbd38d}
.btn.small{padding:4px 10px;font-size:12px}
.btn:disabled{opacity:.5;cursor:not-allowed}
canvas{width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:9px;margin-top:6px}
.note{background:#f8fafc;border-left:3px solid var(--brand);padding:8px 12px;border-radius:6px;font-size:12px;color:#334155;margin:8px 0}
.warnbox{background:#fffaf0;border-left:3px solid var(--warn);padding:8px 12px;border-radius:6px;font-size:12px;color:#744210;margin:8px 0}
.badbox{background:#fff5f5;border-left:3px solid var(--bad);padding:8px 12px;border-radius:6px;font-size:12px;color:#742a2a;margin:8px 0}
details{margin:8px 0}
summary{cursor:pointer;color:var(--brand);font-size:13px}
pre.json{background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:10px;font-size:11px;overflow:auto;max-height:260px}
footer{color:var(--muted);font-size:12px;border-top:1px solid var(--line);padding-top:14px;margin-top:24px}
a{color:var(--brand)}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>大学生日级状态预测 · 实验与模型选择面板</h1>
    <p class="sub">state_model_v2 · 验证集选型 · 测试集只对最终选中方案评估一次 · 离线单文件</p>
    <div class="pills">
      <span class="pill">数据：Human Rhythms（25,046 行 / 93 特征）</span>
      <span class="pill">切分：train 124 人 / validation 22 人 / known-user test 14 人 / new-user test 31 人</span>
      <span class="pill">手写 Ridge + 手写直方图 GBDT（numpy only）</span>
      <span class="pill" id="pill-version">版本 —</span>
    </div>
  </div>
</header>
<main class="wrap">
  <section id="summary-section">
    <h2>0. 最终结果概览</h2>
    <div class="grid-3" id="summary-cards"></div>
    <div class="note" id="summary-note"></div>
  </section>

  <section id="splits-section">
    <h2>1. 数据切分</h2>
    <div class="table-wrap" id="splits-table"></div>
    <div class="note">切分来自 <code>data/processed/split.json</code>，本次模型改进未改动切分；<code>new_user_other</code> 与 <code>demo_only</code> 不参与拟合/调参。冷启动评估把 <code>new_user_test</code> 的 <code>HISTORY_FEATURES</code> 全部置 NaN、<code>data_completeness=0</code>。</div>
  </section>

  <section id="target-section">
    <h2>2. 候选模型、超参与验证集结果</h2>
    <div class="tabs" id="target-tabs"></div>
    <div id="target-panel"></div>
  </section>

  <section id="test-section">
    <h2>3. 测试集结果（最终选中方案，只评估一次）</h2>
    <div id="test-panel"></div>
  </section>

  <section id="config-section">
    <h2>4. 调整训练：生成配置与命令</h2>
    <div class="card">
      <div class="note">
        这里生成的配置可直接交给 <code>scripts/train.py --config</code>。探索阶段建议保持 <b>validation_only</b> 勾选：不会碰测试集，输出到 <code>models/experiments/runs/&lt;name&gt;/</code>，不会覆盖最终 <code>models/</code>。确认方案后，再取消勾选跑一次完整测试评估。
      </div>
      <div class="grid-2">
        <div>
          <h4>GBDT 候选池（最终训练使用的 6 个配置；勾选后参与验证集初筛）</h4>
          <div id="gbdt-pool"></div>
          <details>
            <summary>查看候选池完整 JSON</summary>
            <pre class="json" id="gbdt-pool-json"></pre>
          </details>
        </div>
        <div>
          <h4>添加自定义 GBDT 配置</h4>
          <div class="form-grid">
            <label class="field">max_depth<input type="number" id="cc-depth" value="4" min="1" max="8"></label>
            <label class="field">learning_rate<input type="number" id="cc-lr" value="0.06" step="0.01"></label>
            <label class="field">n_estimators<input type="number" id="cc-n" value="250" min="10"></label>
            <label class="field">min_samples_leaf<input type="number" id="cc-leaf" value="25" min="5"></label>
            <label class="field">min_samples_split<input type="number" id="cc-split" value="50" min="10"></label>
            <label class="field">l2<input type="number" id="cc-l2" value="1.0" step="0.5"></label>
            <label class="field">subsample<input type="number" id="cc-sub" value="0.9" step="0.05" min="0.5" max="1"></label>
            <label class="field">max_features<input type="number" id="cc-mf" value="0.65" step="0.05" min="0.1" max="1"></label>
            <label class="field">loss<select id="cc-loss"><option value="squared">squared</option><option value="huber">huber</option></select></label>
            <label class="field">huber_delta<input type="number" id="cc-delta" value="1.5" step="0.1"></label>
            <label class="field">weight_decay / 年<input type="number" id="cc-decay" value="0" step="0.5"></label>
          </div>
          <div style="margin-top:8px"><button class="btn small" id="add-custom">加入自定义配置</button></div>
          <div id="custom-list" class="small muted" style="margin-top:8px"></div>
        </div>
      </div>
      <hr style="border:0;border-top:1px solid var(--line);margin:14px 0">
      <div class="form-grid">
        <label class="field">运行名（英文/数字/下划线）<input type="text" id="cfg-name" value="my_run"></label>
        <label class="field">hybrid 权重（逗号分隔）<input type="text" id="cfg-hybrid" value="0.85,0.90,0.95"></label>
        <label class="field">seeds（逗号分隔）<input type="text" id="cfg-seeds" value="42,2024,7"></label>
        <label class="field">ridge alphas（逗号分隔）<input type="text" id="cfg-ridge" value="0.1,1,10,100"></label>
        <label class="field">GBDT 需优于 Ridge 的阈值<input type="number" id="cfg-gbdt-margin" value="0.005" step="0.001"></label>
        <label class="field">Hybrid 需优于纯 GBDT 的阈值<input type="number" id="cfg-hybrid-margin" value="0.001" step="0.001"></label>
        <label class="field">冷启动模型需优于全局中位数的阈值<input type="number" id="cfg-cold-margin" value="0.01" step="0.001"></label>
        <label class="field" style="justify-content:flex-end"><span class="check"><input type="checkbox" id="cfg-validation-only" checked> validation_only（推荐；不评估测试集）</span></label>
      </div>
      <div style="margin:12px 0;display:flex;gap:8px;flex-wrap:wrap">
        <button class="btn" id="generate-config">生成配置与 PowerShell 命令</button>
        <button class="btn ghost" id="download-config">下载 config.json</button>
      </div>
      <div id="config-warning"></div>
      <pre class="code" id="config-output"></pre>
      <div class="note small">命令默认在项目根目录 <code>D:\veiledia\Hanako_Shan_Workplace\sklearn\our_agent</code> 下运行。脚本会读取 config 里的 <code>output_dir</code>；若未勾选 validation_only，该次运行会评估测试集，请谨慎。</div>
    </div>
  </section>

  <section id="run-section">
    <h2>5. 加载新 run 的 metrics.json 做对比</h2>
    <div class="card">
      <div class="note">运行 <code>scripts/train.py --config ...</code> 后，用下面的输入框加载该 run 的 <code>metrics.json</code>（通常在 <code>models/experiments/runs/&lt;name&gt;/metrics.json</code>）。validation-only run 的测试列为空，这是预期的。</div>
      <input type="file" id="run-file" accept=".json">
      <div id="run-result" style="margin-top:12px"></div>
    </div>
  </section>

  <footer>
    数据来源：Human Rhythms Dataset（HAI Lab, UVA）；标签为每日问卷自评 1–5，不是临床测量。本面板只读展示已保存的 artifacts，不会重新训练或修改测试集。实验报告见 <code>experiment_report.md</code>，扁平表见 <code>experiments.csv</code>。
  </footer>
</main>

<script id="exp-data" type="application/json">__EXP_JSON__</script>
<script id="val-data" type="application/json">__VAL_JSON__</script>
<script>
(function(){
  "use strict";
  const EXP = JSON.parse(document.getElementById('exp-data').textContent);
  const VAL = JSON.parse(document.getElementById('val-data').textContent);
  const TARGETS = ["sleep_quality","physical_energy","cognitive_energy"];
  const TARGET_CN = {sleep_quality:"睡眠质量", physical_energy:"体力精力", cognitive_energy:"认知精力"};
  const BASELINE_CN = {global_median:"全局中位数", prev1:"上次自评", personal_7d_median:"个人7日中位数", simple_rule:"简单规则"};
  let currentTarget = TARGETS[0];
  let customConfigs = [];
  let lastConfig = null;

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const fmt = (x, n=4) => (x == null || Number.isNaN(Number(x))) ? "—" : Number(x).toFixed(n);
  const fmt3 = (x) => fmt(x, 3);
  const pct = (x) => (x == null || Number.isNaN(Number(x))) ? "—" : (100*Number(x)).toFixed(1) + "%";

  function ppmae(y, p, pid) {
    const sum = new Map(), cnt = new Map();
    for (let i = 0; i < y.length; i++) {
      const k = pid[i];
      sum.set(k, (sum.get(k) || 0) + Math.abs(y[i] - p[i]));
      cnt.set(k, (cnt.get(k) || 0) + 1);
    }
    let total = 0, n = 0;
    for (const [k, s] of sum) { total += s / cnt.get(k); n++; }
    return total / n;
  }
  function hybridPred(v, w) {
    const out = new Array(v.y.length);
    for (let i = 0; i < v.y.length; i++) out[i] = Math.min(5, Math.max(1, w * v.gbdt[i] + (1 - w) * v.r14[i]));
    return out;
  }
  function constPred(v, c) {
    const out = new Array(v.y.length);
    const cc = Math.min(5, Math.max(1, c));
    for (let i = 0; i < v.y.length; i++) out[i] = cc;
    return out;
  }

  function drawLineChart(canvas, xs, ys, opts) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const pad = {l: 56, r: 18, t: 18, b: 38};
    const xmin = opts.xmin, xmax = opts.xmax;
    const ymin = Math.min.apply(null, ys), ymax = Math.max.apply(null, ys);
    const padY = Math.max(0.004, (ymax - ymin) * 0.18);
    const y0 = ymin - padY, y1 = ymax + padY;
    const sx = (x) => pad.l + (x - xmin) / (xmax - xmin) * (W - pad.l - pad.r);
    const sy = (y) => H - pad.b - (y - y0) / (y1 - y0) * (H - pad.t - pad.b);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
    ctx.font = "11px -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif";
    ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const yv = y0 + (y1 - y0) * i / 4;
      const yy = sy(yv);
      ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(W - pad.r, yy); ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(yv.toFixed(3), pad.l - 6, yy);
    }
    const xticks = opts.xticks || [xmin, (xmin + xmax) / 2, xmax];
    for (const xv of xticks) {
      const xx = sx(xv);
      ctx.beginPath(); ctx.moveTo(xx, pad.t); ctx.lineTo(xx, H - pad.b); ctx.strokeStyle = "#f1f5f9"; ctx.stroke();
      ctx.fillStyle = "#64748b"; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(opts.xfmt ? opts.xfmt(xv) : xv.toFixed(2), xx, H - pad.b + 6);
    }
    ctx.beginPath(); ctx.strokeStyle = opts.color || "#2b6cb0"; ctx.lineWidth = 2;
    xs.forEach((x, i) => { const px = sx(x), py = sy(ys[i]); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
    ctx.stroke();
    if (opts.markers) {
      for (const mk of opts.markers) {
        if (mk.x == null || mk.y == null) continue;
        const px = sx(mk.x), py = sy(mk.y);
        ctx.beginPath(); ctx.fillStyle = mk.color || "#2b6cb0"; ctx.arc(px, py, mk.r || 4, 0, Math.PI * 2); ctx.fill();
        if (mk.label) {
          ctx.fillStyle = mk.color || "#2b6cb0"; ctx.font = "11px -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif";
          ctx.textAlign = "left"; ctx.textBaseline = "bottom";
          ctx.fillText(mk.label, Math.min(px + 6, W - 130), Math.max(py - 6, 14));
        }
      }
    }
    ctx.fillStyle = "#475569"; ctx.font = "12px -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    ctx.fillText(opts.xlabel || "", W / 2, H - 2);
    ctx.save(); ctx.translate(13, H / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText(opts.ylabel || "", 0, 0); ctx.restore();
  }

  function targetStatus(target) {
    const t = EXP.targets[target];
    const sel = t.selected;
    const known = sel.test.known_user_test.per_person_mae;
    const p7 = t.baselines.test.known_user_test.personal_7d_median.per_person_mae;
    const gm = t.baselines.test.known_user_test.global_median.per_person_mae;
    if (target === "sleep_quality") {
      if (known <= 0.522) return {text: "达成 ≤0.522", cls: "good"};
      return {text: "未达成 ≤0.522（差 " + (known - 0.522).toFixed(3) + "）", cls: "bad"};
    }
    if (known < p7 && known < gm) return {text: "优于个人7日与全局中位数", cls: "good"};
    if (known < p7 || known < gm) return {text: "部分优于基线", cls: "warn"};
    return {text: "未优于基线", cls: "bad"};
  }
  function coldStatus(target) {
    const t = EXP.targets[target];
    const cold = t.selected.test.new_user_cold_start.per_person_mae;
    const gm = t.baselines.test.new_user_cold_start.global_median.per_person_mae;
    return cold <= gm + 1e-9 ? {text: "不差于全局中位数（持平）", cls: "good"} : {text: "弱于全局中位数", cls: "bad"};
  }

  function renderSummary() {
    $("pill-version").textContent = "版本 " + (EXP.meta.version || "state_model_v2");
    const cards = TARGETS.map((target) => {
      const t = EXP.targets[target];
      const sel = t.selected;
      const st = targetStatus(target);
      const cs = coldStatus(target);
      const known = sel.test.known_user_test.per_person_mae;
      const val = sel.validation.per_person_mae;
      const warm = sel.test.new_user_with_history.per_person_mae;
      const cold = sel.test.new_user_cold_start.per_person_mae;
      const p7 = t.baselines.test.known_user_test.personal_7d_median.per_person_mae;
      const gm = t.baselines.test.known_user_test.global_median.per_person_mae;
      return `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px">
          <div><h3 style="margin:0">${esc(TARGET_CN[target])}</h3><div class="small muted">${esc(sel.type)}${sel.blend ? " · GBDT " + Math.round(100*sel.blend.weight) + "% + 个人14日 " + Math.round(100*(1-sel.blend.weight)) + "%" : ""}</div></div>
          <span class="badge ${st.cls}">${esc(st.text)}</span>
        </div>
        <div class="kpi" style="margin:10px 0 6px"><div class="big">${fmt3(known)}</div><div class="label">known-user test ppMAE（越低越好）</div><div class="sub">验证 ${fmt3(val)} · 个人7日基线 ${fmt3(p7)} · 全局中位数 ${fmt3(gm)}</div></div>
        <div class="stat-row"><span>有历史新用户 ppMAE</span><b>${fmt3(warm)}</b></div>
        <div class="stat-row"><span>冷启动 ppMAE</span><b>${fmt3(cold)}</b></div>
        <div class="stat-row"><span>冷启动状态</span><span class="badge ${cs.cls}">${esc(cs.text)}</span></div>
      </div>`;
    }).join("");
    $("summary-cards").innerHTML = cards;
    $("summary-note").innerHTML = `睡眠质量未达到 ≤0.522（个人7日基线 0.5224）；体力/认知优于个人7日与全局中位数；冷启动三个目标均回退到全局中位数（与基线持平）。纯个人 14 日中位数诊断运行（sleep 测试 0.5525）仅用于诚实说明，不参与最终选型。`;
  }

  function renderSplits() {
    const rows = EXP.splits.map((s) => `<tr><td><code>${esc(s.split)}</code></td><td class="num">${s.rows}</td><td class="num">${s.persons}</td><td>${esc((s.date_range || []).join(" ~ "))}</td><td class="num">${fmt3(s.sleep_mean)}</td><td class="num">${fmt3(s.physical_mean)}</td><td class="num">${fmt3(s.cognitive_mean)}</td><td>${esc(s.used_for)}</td></tr>`).join("");
    $("splits-table").innerHTML = `<table><thead><tr><th>split</th><th class="num">行数</th><th class="num">人数</th><th>日期范围</th><th class="num">sleep 均值</th><th class="num">physical 均值</th><th class="num">cognitive 均值</th><th>用途</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  function renderTabs() {
    $("target-tabs").innerHTML = TARGETS.map((t) => `<button class="tab${t === currentTarget ? " active" : ""}" data-target="${t}">${esc(TARGET_CN[t])}</button>`).join("");
    $("target-tabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      currentTarget = b.dataset.target;
      renderTabs();
      renderTargetPanel(currentTarget);
    }));
  }

  function candidateRows(target) {
    const t = EXP.targets[target];
    const sel = t.selected;
    const rows = [];
    for (const name of ["global_median", "prev1", "personal_7d_median", "simple_rule"]) {
      const val = t.baselines.validation[name] || {};
      const test = (t.baselines.test.known_user_test || {})[name] || {};
      rows.push({name: BASELINE_CN[name] || name, family: "baseline", val: val.per_person_mae, test: test.per_person_mae, selected: false, note: "基线"});
    }
    const r = t.candidates.ridge;
    rows.push({name: `Ridge (alpha=${r.alpha})`, family: "ridge", val: r.validation.per_person_mae, test: sel.type === "ridge" ? sel.test.known_user_test.per_person_mae : null, selected: sel.type === "ridge", note: sel.type === "ridge" ? "最终选中" : "仅验证集"});
    const gb = t.candidates.gbdt;
    rows.push({name: "GBDT 3-seed（最优配置）", family: "gbdt", val: gb.validation.per_person_mae, test: sel.detail === "gbdt" ? sel.test.known_user_test.per_person_mae : null, selected: sel.detail === "gbdt", note: sel.detail === "gbdt" ? "最终选中" : "仅验证集"});
    for (const c of t.candidates.hybrid.candidates) {
      const isSel = sel.detail === "hybrid" && Math.abs(Number(c.weight) - Number((sel.blend || {}).weight ?? -1)) < 1e-9;
      rows.push({name: `GBDT ${Number(c.weight).toFixed(2)} + 个人14日 ${(1 - Number(c.weight)).toFixed(2)}`, family: "hybrid", val: c.validation.per_person_mae, test: isSel ? sel.test.known_user_test.per_person_mae : null, selected: isSel, note: isSel ? "最终选中" : "仅验证集"});
    }
    for (const [k, item] of Object.entries(t.candidates.personal_baselines || {})) {
      rows.push({name: `个人基线 ${k}`, family: "personal", val: item.validation.per_person_mae, test: null, selected: false, note: "仅对照，不选中"});
    }
    for (const [k, item] of Object.entries(t.candidates.cold_start.candidates || {})) {
      const isSel = t.candidates.cold_start.selected === k;
      rows.push({name: `冷启动 ${k}`, family: "cold", val: item.validation.per_person_mae, test: null, selected: isSel, note: "history-masked 验证" + (isSel ? " · 冷启动回退" : "")});
    }
    return rows;
  }

  function renderTargetPanel(target) {
    const t = EXP.targets[target];
    const v = VAL.targets[target];
    const sel = t.selected;
    const rows = candidateRows(target).map((r) => `<tr class="${r.selected ? "selected" : ""}"><td>${esc(r.name)}</td><td>${esc(r.family)}</td><td class="num">${fmt(r.val)}</td><td class="num">${fmt(r.test)}</td><td class="small">${esc(r.note)}</td></tr>`).join("");
    const cfg = JSON.stringify(sel.config || {}, null, 2);
    const blend = sel.blend ? JSON.stringify(sel.blend, null, 2) : "—";
    const st = targetStatus(target);
    const cs = coldStatus(target);
    const hpoRows = (t.hpo || []).map((h) => {
      const c = h.config || {};
      const cfgS = `d${c.max_depth} lr${c.learning_rate} n${c.n_estimators} leaf${c.min_samples_leaf} l2=${c.l2} sub${c.subsample} mf${c.max_features}${c.loss === "huber" ? " huber" + c.huber_delta : ""}${c.weight_decay ? " rec" + c.weight_decay : ""}`;
      return `<tr class="${h.selected_in_final ? "selected" : ""}"><td>${esc(h.name)}</td><td class="small">${esc(cfgS)}</td><td class="num">${fmt(h.validation_ppMAE)}</td><td class="num">${fmt(h.val14_ppMAE)}</td><td class="num">${fmt(h.internal_holdout_ppMAE)}</td><td>${h.selected_in_final ? "是" : ""}</td></tr>`;
    }).join("");
    const hpoBlock = hpoRows
      ? `<h4>GBDT 超参搜索（单 seed；验证 / 14人子集 / 时间外推）</h4><div class="table-wrap"><table><thead><tr><th>配置</th><th>超参</th><th class="num">验证 ppMAE</th><th class="num">14人子集</th><th class="num">时间外推</th><th>最终采用</th></tr></thead><tbody>${hpoRows}</tbody></table></div><div class="note small">${esc(EXP.meta.hpo_protocol || "")}</div>`
      : `<h4>睡眠质量专项实验</h4><div class="note small">验证集上纯个人 14 日中位数（${fmt(t.candidates.personal_baselines.r14.validation.per_person_mae)}）优于 GBDT（${fmt(t.candidates.gbdt.validation.per_person_mae)}）和 hybrid（${fmt(sel.validation.per_person_mae)}）；按项目约束不能选纯基线。时间外推（train 最后 15% 日期）：r7 ${fmt((t.sleep_holdout||{}).r7)}，r14 ${fmt((t.sleep_holdout||{}).r14)}，r7s ${fmt((t.sleep_holdout||{}).r7s)}，r14s ${fmt((t.sleep_holdout||{}).r14s)}，global ${fmt((t.sleep_holdout||{}).global)}。残差建模未带来增益，详见报告 §3.5。</div>`;
    const residualRows = (t.residual_models || []).map((r) => `<tr><td>${esc(r.baseline)}</td><td class="num">${fmt(r.raw_ppMAE)}</td><td class="num">${Number(r.best_weight).toFixed(2)}</td><td class="num">${fmt(r.best_ppMAE)}</td></tr>`).join("");
    const residualBlock = residualRows ? `<details><summary>残差建模实验（预测 y - baseline 再加回 baseline）</summary><div class="table-wrap" style="margin-top:6px"><table><thead><tr><th>baseline</th><th class="num">残差模型原始 ppMAE</th><th class="num">最佳残差权重</th><th class="num">最佳 ppMAE</th></tr></thead><tbody>${residualRows}</tbody></table></div></details>` : "";

    $("target-panel").innerHTML = `
      <div class="card">
        <div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:flex-start">
          <div><h3 style="margin:0">${esc(TARGET_CN[target])} · 最终选中：${esc(sel.type)}</h3><div class="small muted">detail=${esc(sel.detail || "")} · 验证 ppMAE ${fmt(sel.validation.per_person_mae)} · 测试 ppMAE ${fmt(sel.test.known_user_test.per_person_mae)}</div></div>
          <div style="display:flex;gap:6px;flex-wrap:wrap"><span class="badge ${st.cls}">${esc(st.text)}</span><span class="badge ${cs.cls}">${esc(cs.text)}</span></div>
        </div>
        <div class="grid-2" style="margin-top:10px">
          <div><h4>选中模型配置</h4><pre class="json">${esc(cfg)}</pre></div>
          <div><h4>Hybrid / baseline 配置</h4><pre class="json">${esc(blend)}</pre></div>
        </div>
        <div class="note small">测试列只对最终选中的候选/基线展示；未选中的候选只报告验证集结果。冷启动候选的验证列为 history-masked 验证（把个人历史全部置 NaN）。</div>
        <div class="table-wrap"><table><thead><tr><th>模型 / 候选</th><th>类型</th><th class="num">验证 ppMAE</th><th class="num">测试 ppMAE（仅选中）</th><th>说明</th></tr></thead><tbody>${rows}</tbody></table></div>
      </div>
      <div class="card">${hpoBlock}${residualBlock}</div>
      <div class="grid-2">
        <div class="card">
          <h4>Hybrid 权重探索（验证集实时重算）</h4>
          <div class="small muted">预测 = w × GBDT + (1−w) × 个人 14 日中位数；w=1 为纯 GBDT，w=0 为纯个人基线。测试集只评估最终选中的 w。</div>
          <div class="slider-row"><input type="range" id="hybrid-range" min="0" max="1" step="0.01" value="${Number(v.selected_weight).toFixed(2)}"><span class="badge neutral" id="hybrid-weight-label">${Number(v.selected_weight).toFixed(2)}</span></div>
          <div class="small" id="hybrid-text" style="min-height:36px"></div>
          <canvas id="hybrid-chart" width="640" height="220"></canvas>
          <div style="margin-top:6px"><button class="btn small ghost" id="reset-hybrid">重置为最终选中权重</button></div>
        </div>
        <div class="card">
          <h4>冷启动常数探索（验证集实时重算）</h4>
          <div class="small muted">对 history-masked 验证集预测常数 c，计算 ppMAE；最终冷启动回退为训练集全局中位数（睡眠 4.0 / 体力 3.0 / 认知 3.0）。</div>
          <div class="slider-row"><input type="range" id="cold-range" min="1" max="5" step="0.1" value="${Number(v.cold_constant).toFixed(1)}"><span class="badge neutral" id="cold-value-label">${Number(v.cold_constant).toFixed(1)}</span></div>
          <div class="small" id="cold-text" style="min-height:36px"></div>
          <canvas id="cold-chart" width="640" height="220"></canvas>
          <div style="margin-top:6px"><button class="btn small ghost" id="reset-cold">重置为最终选中常数</button></div>
        </div>
      </div>`;

    const hybridRange = $("hybrid-range");
    const coldRange = $("cold-range");
    hybridRange.addEventListener("input", () => updateHybrid(target));
    coldRange.addEventListener("input", () => updateCold(target));
    $("reset-hybrid").addEventListener("click", () => { hybridRange.value = Number(v.selected_weight).toFixed(2); updateHybrid(target); });
    $("reset-cold").addEventListener("click", () => { coldRange.value = Number(v.cold_constant).toFixed(1); updateCold(target); });
    updateHybrid(target);
    updateCold(target);
  }

  function updateHybrid(target) {
    const v = VAL.targets[target];
    const w = parseFloat($("hybrid-range").value);
    $("hybrid-weight-label").textContent = w.toFixed(2);
    const p = hybridPred(v, w);
    const m = ppmae(v.y, p, v.pid);
    const selW = Number(v.selected_weight);
    let text = `当前 w=${w.toFixed(2)}：验证 ppMAE = <b>${m.toFixed(4)}</b>。纯 r14（w=0）验证 ${fmt(v.r14_validation_ppMAE)}；纯 GBDT（w=1）验证 ${fmt(v.gbdt_validation_ppMAE)}。`;
    if (Math.abs(w - selW) < 0.005) {
      text += ` <span class="badge good">最终选中权重</span> 测试：known ${fmt3(v.selected_test.known_user_test.per_person_mae)} / 有历史 ${fmt3(v.selected_test.new_user_with_history.per_person_mae)} / 冷启动 ${fmt3(v.selected_test.new_user_cold_start.per_person_mae)}。`;
    } else {
      text += ` <span class="badge warn">该权重未在测试集评估</span>（测试集只评估最终选中方案；探索请用 validation-only run）。`;
    }
    $("hybrid-text").innerHTML = text;
    const xs = [], ys = [];
    for (let i = 0; i <= 20; i++) { const ww = i / 20; xs.push(ww); ys.push(ppmae(v.y, hybridPred(v, ww), v.pid)); }
    const ySel = ppmae(v.y, hybridPred(v, selW), v.pid);
    const y0 = ppmae(v.y, hybridPred(v, 0), v.pid);
    const y1 = ppmae(v.y, hybridPred(v, 1), v.pid);
    drawLineChart($("hybrid-chart"), xs, ys, {
      xmin: 0, xmax: 1, xlabel: "GBDT 权重 w", ylabel: "验证 ppMAE", color: "#2b6cb0",
      xticks: [0, 0.25, 0.5, 0.75, 1], xfmt: (x) => x.toFixed(2),
      markers: [
        {x: 0, y: y0, color: "#718096", r: 3, label: "r14"},
        {x: 1, y: y1, color: "#718096", r: 3, label: "GBDT"},
        {x: selW, y: ySel, color: "#dd6b20", r: 5, label: "选中 " + selW.toFixed(2)},
        {x: w, y: m, color: "#2f855a", r: 4, label: "当前 " + w.toFixed(2)}
      ]
    });
  }

  function updateCold(target) {
    const v = VAL.targets[target];
    const c = parseFloat($("cold-range").value);
    $("cold-value-label").textContent = c.toFixed(1);
    const m = ppmae(v.y, constPred(v, c), v.pid);
    const selC = Number(v.cold_constant);
    let text = `当前常数 c=${c.toFixed(1)}：history-masked 验证 ppMAE = <b>${m.toFixed(4)}</b>。`;
    if (Math.abs(c - selC) < 0.05) {
      text += ` <span class="badge good">最终冷启动回退</span> 冷启动测试 ppMAE = ${fmt3(v.cold_test_ppMAE)}（全局中位数基线 ${fmt3(v.cold_test_ppMAE)}）。`;
    } else {
      text += ` <span class="badge warn">该常数未在测试集评估</span>。`;
    }
    $("cold-text").innerHTML = text;
    const xs = [], ys = [];
    for (let i = 0; i <= 40; i++) { const cc = 1 + i / 10; xs.push(cc); ys.push(ppmae(v.y, constPred(v, cc), v.pid)); }
    const ySel = ppmae(v.y, constPred(v, selC), v.pid);
    drawLineChart($("cold-chart"), xs, ys, {
      xmin: 1, xmax: 5, xlabel: "冷启动常数 c", ylabel: "history-masked 验证 ppMAE", color: "#c05621",
      xticks: [1, 2, 3, 4, 5], xfmt: (x) => x.toFixed(1),
      markers: [{x: selC, y: ySel, color: "#2f855a", r: 5, label: "选中 " + selC.toFixed(1)}, {x: c, y: m, color: "#dd6b20", r: 4, label: "当前 " + c.toFixed(1)}]
    });
  }

  function renderTestSection() {
    const rows = TARGETS.map((target) => {
      const t = EXP.targets[target];
      const s = t.selected;
      const b = t.baselines.test.known_user_test;
      const coldGm = t.baselines.test.new_user_cold_start.global_median;
      const warmP7 = t.baselines.test.new_user_with_history.personal_7d_median;
      const warmGm = t.baselines.test.new_user_with_history.global_median;
      return `<tr>
        <td><b>${esc(TARGET_CN[target])}</b></td>
        <td>${esc(s.type)}${s.blend ? "（w=" + Number(s.blend.weight).toFixed(2) + "）" : ""}</td>
        <td class="num">${fmt3(s.validation.per_person_mae)}</td>
        <td class="num"><b>${fmt3(s.test.known_user_test.per_person_mae)}</b></td>
        <td class="num">${fmt3(b.personal_7d_median.per_person_mae)}</td>
        <td class="num">${fmt3(b.global_median.per_person_mae)}</td>
        <td class="num">${fmt3(s.test.new_user_with_history.per_person_mae)}</td>
        <td class="num">${fmt3(s.test.new_user_cold_start.per_person_mae)}</td>
        <td class="num">${fmt3(coldGm.per_person_mae)}</td>
      </tr>`;
    }).join("");
    const oldRows = TARGETS.map((target) => {
      const s = EXP.targets[target].selected;
      const old = (EXP.before_v1.selected || {})[target] || {};
      const ot = old.test || {};
      return `<tr>
        <td><b>${esc(TARGET_CN[target])}</b></td>
        <td class="num">${fmt(old.validation_ppMAE)}</td><td class="num">${fmt(s.validation.per_person_mae)}</td>
        <td class="num">${fmt(ot.known_user_test)}</td><td class="num">${fmt(s.test.known_user_test.per_person_mae)}</td>
        <td class="num">${fmt(ot.new_user_with_history)}</td><td class="num">${fmt(s.test.new_user_with_history.per_person_mae)}</td>
        <td class="num">${fmt(ot.new_user_cold_start)}</td><td class="num">${fmt(s.test.new_user_cold_start.per_person_mae)}</td>
      </tr>`;
    }).join("");
    $("test-panel").innerHTML = `
      <div class="card">
        <h4>最终方案 vs 基线（known-user test / 14 人 / 452 行）</h4>
        <div class="table-wrap"><table><thead><tr><th>目标</th><th>选中模型</th><th class="num">验证 ppMAE</th><th class="num">测试 ppMAE</th><th class="num">个人7日</th><th class="num">全局中位数</th><th class="num">有历史新用户</th><th class="num">冷启动</th><th class="num">冷启动全局中位数</th></tr></thead><tbody>${rows}</tbody></table></div>
        <div class="note small">睡眠测试 0.5603 仍差于个人 7 日基线 0.5224；体力/认知优于个人 7 日与全局中位数；冷启动三个目标均等于全局中位数基线。</div>
      </div>
      <div class="card">
        <h4>改进前后对比（v1 → v2）</h4>
        <div class="table-wrap"><table><thead><tr><th>目标</th><th class="num">v1 验证</th><th class="num">v2 验证</th><th class="num">v1 已知测试</th><th class="num">v2 已知测试</th><th class="num">v1 有历史</th><th class="num">v2 有历史</th><th class="num">v1 冷启动</th><th class="num">v2 冷启动</th></tr></thead><tbody>${oldRows}</tbody></table></div>
        <div class="note small">v1 = 上一版 artifact（三个目标均为纯 GBDT，无 hybrid / 冷启动回退）。v2 的物理/认知测试结果与 v1 相比有改善；睡眠有历史新用户改善较明显，但已知用户测试仍略差于个人 7 日基线。</div>
      </div>`;
  }

  function initConfigGenerator() {
    const pool = (EXP.training && EXP.training.gbdt_configs) || [];
    $("gbdt-pool-json").textContent = JSON.stringify(pool, null, 2);
    $("gbdt-pool").innerHTML = pool.map((c, i) => {
      const label = `d${c.max_depth} lr${c.learning_rate} n${c.n_estimators} leaf${c.min_samples_leaf} l2=${c.l2} sub${c.subsample} mf${c.max_features}${c.loss === "huber" ? " huber" + c.huber_delta : ""}${c.weight_decay ? " rec" + c.weight_decay : ""}`;
      return `<label class="check"><input type="checkbox" class="gbdt-pool-cb" value="${i}" checked><span>${esc(label)}</span></label>`;
    }).join("");
    const m = (EXP.training && EXP.training.selection_margins) || {};
    $("cfg-hybrid").value = ((EXP.training && EXP.training.hybrid_weights) || [0.85, 0.9, 0.95]).join(",");
    $("cfg-seeds").value = ((EXP.training && EXP.training.seeds) || [42, 2024, 7]).join(",");
    $("cfg-ridge").value = ((EXP.training && EXP.training.ridge_alphas) || [0.1, 1, 10, 100]).join(",");
    $("cfg-gbdt-margin").value = m.gbdt_over_ridge ?? 0.005;
    $("cfg-hybrid-margin").value = m.hybrid_over_gbdt ?? 0.001;
    $("cfg-cold-margin").value = m.cold_model_over_global_median ?? 0.01;
    $("add-custom").addEventListener("click", addCustomConfig);
    $("generate-config").addEventListener("click", generateConfig);
    $("download-config").addEventListener("click", downloadConfig);
    document.querySelectorAll(".gbdt-pool-cb").forEach((cb) => cb.addEventListener("change", generateConfig));
    ["cfg-hybrid", "cfg-seeds", "cfg-ridge", "cfg-gbdt-margin", "cfg-hybrid-margin", "cfg-cold-margin", "cfg-validation-only"].forEach((id) => $(id).addEventListener("change", generateConfig));
    $("cfg-name").addEventListener("input", generateConfig);
    $("custom-list").addEventListener("click", (e) => {
      const idx = e.target && e.target.dataset ? e.target.dataset.remove : undefined;
      if (idx !== undefined) { customConfigs.splice(Number(idx), 1); renderCustomList(); generateConfig(); }
    });
    generateConfig();
  }

  function addCustomConfig() {
    const cfg = {
      max_depth: parseInt($("cc-depth").value, 10) || 3,
      learning_rate: parseFloat($("cc-lr").value) || 0.05,
      n_estimators: parseInt($("cc-n").value, 10) || 200,
      min_samples_leaf: parseInt($("cc-leaf").value, 10) || 25,
      min_samples_split: parseInt($("cc-split").value, 10) || 50,
      l2: parseFloat($("cc-l2").value) || 1.0,
      subsample: parseFloat($("cc-sub").value) || 0.9,
      max_features: parseFloat($("cc-mf").value) || 0.7,
      n_iter_no_change: 20,
      tol: 0.0001
    };
    if ($("cc-loss").value === "huber") { cfg.loss = "huber"; cfg.huber_delta = parseFloat($("cc-delta").value) || 1.5; }
    const decay = parseFloat($("cc-decay").value) || 0;
    if (decay > 0) cfg.weight_decay = decay;
    customConfigs.push(cfg);
    renderCustomList();
    generateConfig();
  }
  function renderCustomList() {
    if (!customConfigs.length) { $("custom-list").innerHTML = "尚未添加自定义配置。"; return; }
    $("custom-list").innerHTML = customConfigs.map((c, i) => `<div style="display:flex;gap:8px;align-items:center;margin:4px 0"><code style="flex:1;white-space:normal">${esc(JSON.stringify(c))}</code><button class="btn small warn" data-remove="${i}">移除</button></div>`).join("");
  }

  function parseList(id, numeric) {
    return $(id).value.split(",").map((s) => s.trim()).filter(Boolean).map((s) => numeric ? Number(s) : s).filter((x) => !numeric || !Number.isNaN(x));
  }

  function currentConfig() {
    const pool = (EXP.training && EXP.training.gbdt_configs) || [];
    const configs = [];
    document.querySelectorAll(".gbdt-pool-cb:checked").forEach((cb) => configs.push(JSON.parse(JSON.stringify(pool[Number(cb.value)]))));
    for (const c of customConfigs) configs.push(JSON.parse(JSON.stringify(c)));
    const name = ($("cfg-name").value || "my_run").trim().replace(/[^a-zA-Z0-9_\-]/g, "_") || "my_run";
    return {
      name: name,
      output_dir: "models/experiments/runs/" + name,
      validation_only: $("cfg-validation-only").checked,
      gbdt_configs: configs,
      hybrid_weights: parseList("cfg-hybrid", true),
      seeds: parseList("cfg-seeds", true),
      ridge_alphas: parseList("cfg-ridge", true),
      gbdt_over_ridge_margin: Number($("cfg-gbdt-margin").value),
      hybrid_over_gbdt_margin: Number($("cfg-hybrid-margin").value),
      cold_model_over_global_median_margin: Number($("cfg-cold-margin").value)
    };
  }

  function generateConfig() {
    const cfg = currentConfig();
    lastConfig = cfg;
    const json = JSON.stringify(cfg, null, 2);
    const name = cfg.name;
    const cmd = [
      "$cfg = @'",
      json,
      "'@",
      "New-Item -ItemType Directory -Force -Path models\\experiments\\runs\\" + name + " | Out-Null",
      "Set-Content -Path models\\experiments\\runs\\" + name + "\\config.json -Value $cfg -Encoding UTF8",
      "& 'D:\\ProgramFiles\\miniconda3\\envs\\sklearn-env\\python.exe' scripts\\train.py --config models\\experiments\\runs\\" + name + "\\config.json" + (cfg.validation_only ? " --validation-only" : "")
    ].join("\n");
    $("config-output").textContent = cmd;
    const warnings = [];
    if (!cfg.gbdt_configs.length) warnings.push("GBDT 候选池为空：请至少勾选一个配置或添加自定义配置。");
    if (!cfg.hybrid_weights.length) warnings.push("hybrid_weights 为空：请填写至少一个 0–1 之间的权重。");
    if (!cfg.seeds.length) warnings.push("seeds 为空：请填写至少一个整数 seed。");
    if (!cfg.ridge_alphas.length) warnings.push("ridge_alphas 为空：请填写至少一个 alpha。");
    if (!cfg.validation_only) warnings.push("未勾选 validation_only：这次运行会评估测试集。测试集只应评估一次，探索阶段请勾选 validation_only。");
    $("config-warning").innerHTML = warnings.length ? `<div class="warnbox">${warnings.map(esc).join("<br>")}</div>` : `<div class="note small">当前为 validation-only 探索运行：不会评估测试集，输出到 <code>${esc(cfg.output_dir)}</code>。</div>`;
    $("generate-config").disabled = !cfg.gbdt_configs.length;
    $("download-config").disabled = !cfg.gbdt_configs.length;
  }

  function downloadConfig() {
    if (!lastConfig) return;
    const blob = new Blob([JSON.stringify(lastConfig, null, 2)], {type: "application/json"});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = (lastConfig.name || "config") + ".json";
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function initRunLoader() {
    $("run-file").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const data = JSON.parse(reader.result);
          renderRun(data, file.name);
        } catch (err) {
          $("run-result").innerHTML = `<div class="badbox">解析失败：${esc(err.message)}</div>`;
        }
      };
      reader.readAsText(file, "utf-8");
    });
  }
  function renderRun(data, filename) {
    if (!data || !data.targets) { $("run-result").innerHTML = `<div class="badbox">这不是一个 metrics.json（缺少 targets）。</div>`; return; }
    const mode = data.evaluation_mode || "unknown";
    const label = data.run_label || filename;
    let rows = "";
    for (const target of TARGETS) {
      const r = data.targets[target];
      if (!r) continue;
      const s = r.selected || {};
      const fin = EXP.targets[target].selected;
      const val = s.validation ? s.validation.per_person_mae : null;
      const test = s.test && s.test.known_user_test ? s.test.known_user_test.per_person_mae : null;
      const finVal = fin.validation ? fin.validation.per_person_mae : null;
      const finTest = fin.test && fin.test.known_user_test ? fin.test.known_user_test.per_person_mae : null;
      const dv = (val != null && finVal != null) ? val - finVal : null;
      const dt = (test != null && finTest != null) ? test - finTest : null;
      rows += `<tr><td><b>${esc(TARGET_CN[target])}</b></td><td>${esc(s.type || "—")}</td><td class="num">${fmt(val)}</td><td class="num">${fmt(finVal)}</td><td class="num">${dv == null ? "—" : (dv <= 0 ? "▼ " : "▲ ") + Math.abs(dv).toFixed(4)}</td><td class="num">${test == null ? "未评估" : fmt(test)}</td><td class="num">${fmt(finTest)}</td><td class="num">${dt == null ? "—" : (dt <= 0 ? "▼ " : "▲ ") + Math.abs(dt).toFixed(4)}</td></tr>`;
    }
    $("run-result").innerHTML = `
      <div class="note"><b>${esc(label)}</b> · mode=${esc(mode)} · generated_at=${esc(data.generated_at || "—")} · ${esc(data.selection_rule || "")}</div>
      <div class="table-wrap"><table><thead><tr><th>目标</th><th>run 选中类型</th><th class="num">run 验证</th><th class="num">最终 验证</th><th class="num">Δ 验证</th><th class="num">run 已知测试</th><th class="num">最终 已知测试</th><th class="num">Δ 测试</th></tr></thead><tbody>${rows}</tbody></table></div>
      <div class="note small">Δ = run − 最终；负数表示 run 更好。validation-only run 的测试列为“未评估”，这是预期行为；确认方案后请取消 validation_only 再跑一次完整评估。</div>`;
  }

  document.addEventListener("DOMContentLoaded", () => {
    renderSummary();
    renderSplits();
    renderTabs();
    renderTargetPanel(currentTarget);
    renderTestSection();
    initConfigGenerator();
    initRunLoader();
  });
})();
</script>
</body>
</html>
"""


def build_dashboard(experiments: dict[str, Any], val_predictions: dict[str, Any], out_path: Path) -> None:
    exp_json = json.dumps(experiments, ensure_ascii=False).replace("</", "<\\/")
    val_json = json.dumps(val_predictions, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__EXP_JSON__", exp_json).replace("__VAL_JSON__", val_json)
    out_path.write_text(html, encoding="utf-8")
