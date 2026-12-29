"""Self-contained live HTML visualizer for Perception Trace & Memory 8-Stage Funnel Trace.

Served by FrontierHttpServer at GET /debug/traces and GET /api/debug/traces/view
only when enable_memory_debug=True. Zero external CDN or build dependencies.
"""
from __future__ import annotations


def render_trace_visualizer_html() -> str:
    return _HTML_TEMPLATE


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EthBot Trace Visualizer — Perception &amp; Memory 8-Stage Funnel</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1c222b;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --green-bg: rgba(63, 185, 80, 0.14);
    --red: #f85149;
    --red-bg: rgba(248, 81, 73, 0.14);
    --amber: #d29922;
    --amber-bg: rgba(210, 153, 34, 0.16);
    --purple: #bc8cff;
    --purple-bg: rgba(188, 140, 255, 0.15);
    --cyan: #39c5cf;
    --cyan-bg: rgba(57, 197, 207, 0.14);
    --radius: 8px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.5;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    background: rgba(13, 17, 23, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 15px;
    letter-spacing: 0.2px;
  }
  .brand .tag {
    font-size: 11px;
    font-weight: 600;
    color: var(--cyan);
    background: var(--cyan-bg);
    border: 1px solid rgba(57, 197, 207, 0.35);
    border-radius: 999px;
    padding: 2px 8px;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }
  .tabs {
    display: inline-flex;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 2px;
  }
  .tab-btn {
    background: transparent;
    border: none;
    color: var(--muted);
    padding: 6px 12px;
    border-radius: 6px;
    cursor: pointer;
    font-weight: 600;
    font-size: 12px;
  }
  .tab-btn.active {
    background: var(--accent);
    color: #0d1117;
  }
  input[type="text"], input[type="password"] {
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 12px;
    outline: none;
  }
  input:focus { border-color: var(--accent); }
  button.btn {
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  button.btn:hover { border-color: var(--accent); color: var(--accent); }
  button.btn-primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #0d1117;
  }
  button.btn-primary:hover { filter: brightness(1.08); color: #0d1117; }
  button.btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .layout {
    display: grid;
    grid-template-columns: 310px 1fr;
    min-height: calc(100vh - 54px);
  }
  @media (max-width: 960px) {
    .layout { grid-template-columns: 1fr; }
    aside { border-right: none; border-bottom: 1px solid var(--border); max-height: 280px; }
  }
  aside {
    border-right: 1px solid var(--border);
    background: var(--panel);
    overflow-y: auto;
    max-height: calc(100vh - 54px);
  }
  .sidebar-head {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--muted);
    font-size: 12px;
  }
  .trace-item {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    transition: background 0.12s;
  }
  .trace-item:hover { background: var(--panel-2); }
  .trace-item.active {
    background: rgba(88, 166, 255, 0.12);
    border-left: 3px solid var(--accent);
    padding-left: 9px;
  }
  .trace-item-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
  }
  .mono { font-family: var(--mono); }
  .muted { color: var(--muted); }
  main {
    padding: 16px 20px 40px;
    overflow-x: hidden;
  }
  .banner {
    background: var(--amber-bg);
    border: 1px solid rgba(210, 153, 34, 0.45);
    color: #f2cc60;
    padding: 10px 14px;
    border-radius: var(--radius);
    margin-bottom: 14px;
    display: none;
  }
  .banner.error {
    background: var(--red-bg);
    border-color: rgba(248, 81, 73, 0.45);
    color: #ffa198;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
    margin-bottom: 16px;
  }
  .card.highlight {
    border-color: rgba(88, 166, 255, 0.5);
    background: linear-gradient(180deg, rgba(88, 166, 255, 0.08), var(--panel));
  }
  .card-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
  }
  .card-title {
    font-size: 14px;
    font-weight: 700;
    margin: 0;
  }
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 10px;
  }
  .metric {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
  }
  .metric .label {
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 2px;
  }
  .metric .value {
    font-size: 15px;
    font-weight: 700;
    font-family: var(--mono);
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .b-ok, .b-green { color: var(--green); background: var(--green-bg); border-color: rgba(63,185,80,0.35); }
  .b-failed, .b-red { color: var(--red); background: var(--red-bg); border-color: rgba(248,81,73,0.35); }
  .b-degraded, .b-amber { color: var(--amber); background: var(--amber-bg); border-color: rgba(210,153,34,0.35); }
  .b-purple { color: var(--purple); background: var(--purple-bg); border-color: rgba(188,140,255,0.35); }
  .b-cyan { color: var(--cyan); background: var(--cyan-bg); border-color: rgba(57,197,207,0.35); }
  .b-blue { color: var(--accent); background: rgba(88,166,255,0.14); border-color: rgba(88,166,255,0.35); }
  .b-muted { color: var(--muted); background: rgba(139,148,158,0.12); border-color: var(--border); }
  .chip-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .iter-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill-btn {
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 12px;
    cursor: pointer;
    font-weight: 600;
  }
  .pill-btn.active {
    background: rgba(88, 166, 255, 0.18);
    border-color: var(--accent);
    color: var(--accent);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  th, td {
    text-align: left;
    padding: 7px 8px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  th {
    color: var(--muted);
    font-weight: 600;
    background: var(--panel-2);
    position: sticky;
    top: 0;
  }
  .table-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 6px;
  }
  /* Entered context cards */
  .ctx-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 10px;
  }
  .ctx-item {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
  }
  .ctx-item-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 6px;
  }
  .score-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin: 6px 0;
    font-family: var(--mono);
    font-size: 11px;
  }
  .score-chip {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
    color: var(--text);
  }
  .preview {
    color: #c9d1d9;
    font-size: 12px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  details > summary {
    cursor: pointer;
    color: var(--accent);
    font-size: 12px;
    margin-top: 4px;
  }
  /* 8-Stage Elimination Funnel */
  .funnel-stage {
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 10px;
    background: var(--panel-2);
    overflow: hidden;
  }
  .funnel-stage.expanded { border-color: var(--accent); }
  .funnel-head {
    padding: 10px 12px;
    cursor: pointer;
    display: grid;
    grid-template-columns: minmax(210px, 1.2fr) minmax(160px, 1fr) auto;
    gap: 12px;
    align-items: center;
  }
  .funnel-head:hover { background: rgba(88, 166, 255, 0.06); }
  .funnel-bar-track {
    height: 12px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
    display: flex;
  }
  .funnel-bar-pass { background: var(--green); height: 100%; }
  .funnel-bar-elim { background: var(--red); height: 100%; opacity: 0.78; }
  .funnel-counts {
    font-family: var(--mono);
    font-size: 12px;
    white-space: nowrap;
  }
  .funnel-body {
    border-top: 1px solid var(--border);
    padding: 12px;
    background: var(--bg);
  }
  .funnel-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }
  .funnel-cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }
  @media (max-width: 900px) {
    .funnel-cols { grid-template-columns: 1fr; }
    .funnel-head { grid-template-columns: 1fr; }
  }
  .funnel-col {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px;
    max-height: 420px;
    overflow-y: auto;
  }
  .funnel-col h4 {
    margin: 0 0 8px 0;
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .stage-entry {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 9px;
    margin-bottom: 8px;
    background: var(--panel-2);
  }
  .stage-entry-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 4px;
  }
  .empty-state {
    text-align: center;
    padding: 36px 16px;
    color: var(--muted);
  }
  .preview-box {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 12px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>EthBot Trace Visualizer</span>
    <span class="tag">Perception + Memory 8-Stage Funnel</span>
  </div>
  <div class="controls">
    <div class="tabs" role="tablist">
      <button id="tab-perception" class="tab-btn active" onclick="switchModule('perception')">Perception Trace</button>
      <button id="tab-memory" class="tab-btn" onclick="switchModule('memory')">Memory Trace</button>
    </div>
    <input id="session-filter" type="text" placeholder="Session ID 过滤 (可选)" style="width:170px" />
    <input id="token-input" type="password" placeholder="Bearer Token (可选)" style="width:155px" />
    <button class="btn" onclick="refreshAll()">刷新</button>
  </div>
</header>

<div class="layout">
  <aside>
    <div class="sidebar-head">
      <span id="sidebar-title">Perception 轮次列表</span>
      <span id="sidebar-count" class="mono">0</span>
    </div>
    <div id="trace-list"></div>
  </aside>
  <main>
    <div id="banner" class="banner"></div>
    <div id="main-content">
      <div class="empty-state">加载 Trace 数据中…</div>
    </div>
  </main>
</div>

<script>
const STATE = {
  module: 'perception',
  rows: [],
  selectedId: null,
  selectedIteration: null,
  expandedStages: new Set([1, 2, 3, 4, 5, 6, 7, 8]),
  cardFilter: 'all',
  cardSearch: '',
  currentMemoryDetail: null,
  currentPerceptionDetail: null,
};

function esc(v) {
  if (v === null || v === undefined) return '';
  return String(v)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtNum(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  const n = Number(v);
  return Number.isInteger(n) ? String(n) : n.toFixed(digits);
}

function fmtPct(v) {
  if (v === null || v === undefined) return '-';
  return (Number(v) * 100).toFixed(1) + '%';
}

function showBanner(msg, isError = false) {
  const el = document.getElementById('banner');
  if (!msg) { el.style.display = 'none'; return; }
  el.textContent = msg;
  el.className = 'banner' + (isError ? ' error' : '');
  el.style.display = 'block';
}

function getToken() {
  const input = document.getElementById('token-input');
  const v = (input.value || '').trim();
  if (v) {
    try { sessionStorage.setItem('ethbot_debug_token', v); } catch (_) {}
    return v;
  }
  try { return sessionStorage.getItem('ethbot_debug_token') || ''; } catch (_) { return ''; }
}

async function apiGet(path) {
  const headers = {};
  const token = getToken();
  if (token) headers['Authorization'] = 'Bearer ' + token;
  const resp = await fetch(path, { headers });
  if (resp.status === 401) {
    showBanner('接口返回 401 Unauthorized：请在顶部输入 Bearer Token 后点击「刷新」。', true);
    throw new Error('unauthorized');
  }
  if (!resp.ok) {
    let err = 'HTTP ' + resp.status;
    try { const data = await resp.json(); if (data.error) err += ': ' + data.error; } catch (_) {}
    showBanner(err, true);
    throw new Error(err);
  }
  showBanner('');
  return await resp.json();
}

function statusBadge(status) {
  const cls = status === 'ok' || status === 'built' ? 'b-ok'
    : status === 'degraded' ? 'b-degraded'
    : status === 'failed' ? 'b-failed' : 'b-muted';
  return `<span class="badge ${cls}">${esc(status || 'unknown')}</span>`;
}

function layerBadge(layer) {
  const map = {
    L3: ['b-purple', 'L3 置顶'],
    L2: ['b-cyan', 'L2 摘要'],
    L1: ['b-blue', 'L1 卡片'],
    L0: ['b-amber', 'L0 原文'],
    DOC: ['b-muted', '文档'],
  };
  const [cls, label] = map[layer] || ['b-muted', layer || '-'];
  return `<span class="badge ${cls}">${esc(label)}</span>`;
}

function switchModule(mod, targetId = null) {
  STATE.module = mod;
  STATE.selectedIteration = null;
  document.getElementById('tab-perception').classList.toggle('active', mod === 'perception');
  document.getElementById('tab-memory').classList.toggle('active', mod === 'memory');
  document.getElementById('sidebar-title').textContent =
    mod === 'perception' ? 'Perception 轮次列表' : 'Memory 轮次列表';
  if (targetId) STATE.selectedId = targetId;
  refreshAll(targetId);
}

async function refreshAll(preferId = null) {
  const session = (document.getElementById('session-filter').value || '').trim();
  const qs = new URLSearchParams({ module: STATE.module, limit: '50', offset: '0' });
  if (session) qs.set('session_id', session);
  try {
    const data = await apiGet('/api/debug/traces?' + qs.toString());
    STATE.rows = data.rows || [];
    document.getElementById('sidebar-count').textContent = String(data.total ?? STATE.rows.length);
    renderSidebar();
    const idKey = STATE.module === 'perception' ? 'turn_id' : 'trace_id';
    const nextId = preferId || (STATE.rows.some(r => r[idKey] === STATE.selectedId) ? STATE.selectedId : (STATE.rows[0]?.[idKey] || null));
    if (nextId) {
      await selectTrace(nextId);
    } else {
      renderEmptyMain();
    }
  } catch (e) {
    if (e.message !== 'unauthorized') {
      document.getElementById('main-content').innerHTML = `<div class="empty-state">无法加载数据：${esc(e.message)}</div>`;
    }
  }
}

function renderEmptyMain() {
  if (STATE.module === 'memory') {
    document.getElementById('main-content').innerHTML = renderLivePreviewBox() +
      '<div class="empty-state">暂无已落库的 Memory Trace。可直接在上方输入 Query 实时预览八阶段召回漏斗。</div>';
  } else {
    document.getElementById('main-content').innerHTML = '<div class="empty-state">暂无已落库的 Perception Trace。</div>';
  }
}

function renderSidebar() {
  const list = document.getElementById('trace-list');
  if (!STATE.rows.length) {
    list.innerHTML = '<div class="empty-state">暂无记录</div>';
    return;
  }
  const idKey = STATE.module === 'perception' ? 'turn_id' : 'trace_id';
  list.innerHTML = STATE.rows.map(row => {
    const id = row[idKey];
    const active = id === STATE.selectedId ? ' active' : '';
    const extra = STATE.module === 'perception'
      ? `${row.auto_recall_triggered ? '<span class="badge b-blue">自动召回:' + esc(row.auto_recall_count ?? 0) + '</span>' : '<span class="badge b-muted">无召回</span>'}
         ${row.pinned_preference_count ? '<span class="badge b-purple">L3:' + esc(row.pinned_preference_count) + '</span>' : ''}
         ${row.has_memory_digest ? '<span class="badge b-cyan">L2</span>' : ''}`
      : `<span class="badge b-green">入选:${esc(row.selected_count ?? 0)}</span>
         <span class="badge b-muted">候选:${esc(row.candidate_count ?? 0)}</span>
         <span class="badge b-muted">${esc(row.duration_ms ?? 0)}ms</span>`;
    return `<div class="trace-item${active}" onclick="selectTrace('${esc(id)}')">
      <div class="trace-item-top">
        <span class="mono" style="font-size:12px;font-weight:600">${esc(row.turn_id || id)}</span>
        ${statusBadge(row.status)}
      </div>
      <div class="muted mono" style="font-size:11px;margin-bottom:4px">session: ${esc(row.session_id || '-')}</div>
      <div style="display:flex;flex-wrap:wrap;gap:4px">${extra}</div>
    </div>`;
  }).join('');
}

async function selectTrace(id, iteration = null) {
  STATE.selectedId = id;
  STATE.selectedIteration = iteration;
  renderSidebar();
  if (STATE.module === 'perception') {
    const qs = new URLSearchParams({ turn_id: id });
    if (iteration) qs.set('iteration', String(iteration));
    const detail = await apiGet('/api/debug/memory/trace?' + qs.toString());
    STATE.currentPerceptionDetail = detail;
    renderPerceptionDetail(detail);
  } else {
    const detail = await apiGet('/api/debug/traces/memory?trace_id=' + encodeURIComponent(id));
    STATE.currentMemoryDetail = detail;
    renderMemoryDetail(detail);
  }
}

function jumpToMemoryTrace(memoryTraceId) {
  if (!memoryTraceId) return;
  switchModule('memory', memoryTraceId);
}

function renderPerceptionDetail(data) {
  const s = data.summary || {};
  const b = data.build || null;
  const mr = b && b.memory_recall ? b.memory_recall : null;
  const iters = data.iterations || [];
  const memTraceId = data.memory_trace_id || null;

  const metricsHtml = `
    <div class="card">
      <div class="card-head">
        <h3 class="card-title">Perception Turn 指标 · <span class="mono">${esc(data.turn_id || '-')}</span></h3>
        <div>${statusBadge(s.status || (b && b.status))}</div>
      </div>
      <div class="metrics-grid">
        <div class="metric"><div class="label">构建次数</div><div class="value">${esc(s.build_count ?? iters.length)}</div></div>
        <div class="metric"><div class="label">耗时 (ms)</div><div class="value">${esc(s.build_duration_ms ?? (b && b.build_duration_ms) ?? '-')}</div></div>
        <div class="metric"><div class="label">Input / Output Tokens</div><div class="value">${esc(s.input_token_count ?? '-')} / ${esc(s.output_token_count ?? '-')}</div></div>
        <div class="metric"><div class="label">Cache Hit Rate</div><div class="value">${esc(fmtPct(s.cache_hit_rate))}</div></div>
        <div class="metric"><div class="label">Anchor 状态</div><div class="value">${esc(s.anchor_status ?? (b && b.anchor_status) ?? '-')}</div></div>
        <div class="metric"><div class="label">Admission 模式</div><div class="value">${esc(s.admission_mode ?? (b && b.admission_mode) ?? '-')}</div></div>
      </div>
    </div>`;

  const recallCardHtml = `
    <div class="card highlight">
      <div class="card-head">
        <h3 class="card-title">记忆自动召回可见性（Memory Auto-Recall）</h3>
        <div style="display:flex;gap:8px;align-items:center">
          ${mr && mr.auto_recall_triggered ? '<span class="badge b-green">已触发自动召回</span>' : '<span class="badge b-muted">未触发自动召回</span>'}
          <button class="btn btn-primary" ${memTraceId ? '' : 'disabled'} onclick="jumpToMemoryTrace('${esc(memTraceId || '')}')">
            跳转查看对应 Memory 八阶段 Trace →
          </button>
        </div>
      </div>
      ${mr ? `
        <div class="metrics-grid" style="margin-bottom:10px">
          <div class="metric"><div class="label">P0 手册注入</div><div class="value">${mr.manual_injected ? 'YES' : 'NO'} (${esc(mr.document_count)} 篇文档)</div></div>
          <div class="metric"><div class="label">L3 置顶偏好</div><div class="value">${esc(mr.pinned_preference_count)}</div></div>
          <div class="metric"><div class="label">L2 演进摘要</div><div class="value">${mr.has_digest ? esc(mr.digest_chars) + ' chars' : '无'}</div></div>
          <div class="metric"><div class="label">P1 动态召回总计</div><div class="value">${esc(mr.recalled_count)}</div></div>
          <div class="metric"><div class="label">L1 事实 / 经验 / L0 原文</div><div class="value">${esc(mr.recalled_fact_count)} / ${esc(mr.recalled_experience_count)} / ${esc(mr.recalled_episode_count)}</div></div>
        </div>
        ${mr.pinned_refs && mr.pinned_refs.length ? `
          <div style="margin-bottom:8px"><span class="muted">L3 置顶引用：</span>
            <div class="chip-list">${mr.pinned_refs.map(r => `<span class="badge b-purple mono">${esc(r)}</span>`).join('')}</div>
          </div>` : ''}
        ${mr.recalled_refs && mr.recalled_refs.length ? `
          <div style="margin-bottom:8px"><span class="muted">P1 动态召回引用：</span>
            <div class="chip-list">${mr.recalled_refs.map(r => `<span class="badge b-blue mono">${esc(r)}</span>`).join('')}</div>
          </div>` : ''}
        ${mr.included_experience_message_ids && mr.included_experience_message_ids.length ? `
          <div><span class="muted">注入的 system_injected 消息 ID：</span>
            <div class="chip-list">${mr.included_experience_message_ids.map(id => `<span class="badge b-muted mono">${esc(id)}</span>`).join('')}</div>
          </div>` : ''}
      ` : '<div class="muted">该历史 Trace 未记录 memory_recall 摘要字段。</div>'}
    </div>`;

  const iterHtml = iters.length ? `
    <div class="iter-bar">
      ${iters.map(it => {
        const active = b && b.iteration === it.iteration ? ' active' : '';
        return `<button class="pill-btn${active}" onclick="selectTrace('${esc(data.turn_id)}', ${Number(it.iteration)})">
          Iteration ${esc(it.iteration)} (${esc(it.status)})
        </button>`;
      }).join('')}
    </div>` : '';

  const records = (b && b.records) || [];
  const recordsHtml = `
    <div class="card">
      <div class="card-head">
        <h3 class="card-title">P0 / P1 / P2 / P3 上下文分级决策记录（${records.length} 项）</h3>
      </div>
      ${iterHtml}
      ${records.length ? `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Item Name</th>
                <th>Priority</th>
                <th>Kind</th>
                <th>Decision</th>
                <th>Reason</th>
                <th>Admission</th>
              </tr>
            </thead>
            <tbody>
              ${records.map(r => `
                <tr>
                  <td class="mono">${esc(r.item_name)}</td>
                  <td><span class="badge b-blue">${esc(r.priority)}</span></td>
                  <td class="mono">${esc(r.kind)}</td>
                  <td><span class="badge ${r.decision === 'selected' ? 'b-green' : r.decision === 'dropped' ? 'b-red' : 'b-amber'}">${esc(r.decision)}</span></td>
                  <td class="mono">${esc(r.reason)}</td>
                  <td class="mono">${esc(r.admission_action || '-')}${r.admission_reason ? ' (' + esc(r.admission_reason) + ')' : ''}</td>
                </tr>`).join('')}
            </tbody>
          </table>
        </div>` : '<div class="muted">无分级记录。</div>'}
    </div>`;

  document.getElementById('main-content').innerHTML = metricsHtml + recallCardHtml + recordsHtml;
}

function renderLivePreviewBox() {
  return `
    <div class="card">
      <div class="preview-box">
        <strong style="font-size:12px">实时召回演练：</strong>
        <input id="live-query" type="text" placeholder="输入任意 Query 实时预览 8 阶段淘汰漏斗…" style="flex:1;min-width:220px" />
        <input id="live-user" type="text" placeholder="user_id (默认 frontier)" style="width:140px" />
        <button class="btn btn-primary" onclick="runLivePreview()">运行实时预览</button>
      </div>
    </div>`;
}

async function runLivePreview() {
  const q = (document.getElementById('live-query')?.value || '').trim();
  const userId = (document.getElementById('live-user')?.value || '').trim();
  const qs = new URLSearchParams({ query: q });
  if (userId) qs.set('user_id', userId);
  const res = await apiGet('/api/debug/memory/context?' + qs.toString());
  const synthetic = {
    trace: { trace_id: 'live-preview', turn_id: 'live-preview', status: 'ok', duration_ms: 0, scope_key: res.scope_key },
    summary: { selected_count: (res.snapshot?.experience_entries || []).length, candidate_count: (res.all_cards || []).length },
    recall_funnel: res.recall_funnel,
    entered_context: res.entered_context || [],
    all_cards: res.all_cards || [],
    all_episodes_summary: res.all_episodes_summary,
  };
  STATE.currentMemoryDetail = synthetic;
  renderMemoryDetail(synthetic);
}

function renderScoreChips(scores) {
  if (!scores) return '';
  const pairs = [
    ['final', scores.final_score],
    ['rank', scores.final_rank ? '#' + scores.final_rank : null],
    ['bm25', scores.bm25_score],
    ['vec', scores.vector_score],
    ['rrf', scores.rrf_score],
    ['ppr', scores.ppr_score],
    ['boost', scores.graph_boost],
    ['rerank', scores.rerank_score],
    ['rrRank', scores.rerank_rank ? '#' + scores.rerank_rank : null],
  ].filter(([, val]) => val !== null && val !== undefined);
  if (!pairs.length) return '';
  return `<div class="score-row">${pairs.map(([k, v]) =>
    `<span class="score-chip">${esc(k)}: <strong>${typeof v === 'string' ? esc(v) : esc(fmtNum(v, 4))}</strong></span>`
  ).join('')}</div>`;
}

function toggleStage(idx) {
  if (STATE.expandedStages.has(idx)) STATE.expandedStages.delete(idx);
  else STATE.expandedStages.add(idx);
  if (STATE.currentMemoryDetail) renderMemoryDetail(STATE.currentMemoryDetail);
}

function setCardFilter(val) {
  STATE.cardFilter = val;
  if (STATE.currentMemoryDetail) renderMemoryDetail(STATE.currentMemoryDetail);
}

function setCardSearch(val) {
  STATE.cardSearch = val;
  if (STATE.currentMemoryDetail) renderMemoryDetail(STATE.currentMemoryDetail);
}

function renderMemoryDetail(data) {
  const tr = data.trace || {};
  const sum = data.summary || {};
  const funnel = data.recall_funnel || null;
  const entered = data.entered_context || [];
  const allCards = data.all_cards || [];
  const epSum = data.all_episodes_summary || null;

  const headerHtml = `
    <div class="card">
      <div class="card-head">
        <h3 class="card-title">Memory Trace · <span class="mono">${esc(tr.turn_id || tr.trace_id || '-')}</span></h3>
        <div style="display:flex;gap:6px;align-items:center">
          ${statusBadge(tr.status)}
          ${funnel ? `<span class="badge b-cyan">Intent: ${esc(funnel.query_intent)}</span>` : ''}
        </div>
      </div>
      <div class="metrics-grid">
        <div class="metric"><div class="label">查询 Query</div><div class="value" style="font-size:12px;font-weight:500">${esc(funnel?.query || '(空查询)')}</div></div>
        <div class="metric"><div class="label">最终进入上下文</div><div class="value">${esc(entered.length)} 项</div></div>
        <div class="metric"><div class="label">动态漏斗进入 (L1+L0)</div><div class="value">${esc(funnel?.summary?.final_passed_count ?? sum.selected_count ?? 0)}</div></div>
        <div class="metric"><div class="label">全量卡片数</div><div class="value">${esc(allCards.length)}</div></div>
        <div class="metric"><div class="label">L0 原文池 / 入选</div><div class="value">${epSum ? esc(epSum.total_in_scope) + ' / ' + esc(epSum.selected_count) : '-'}</div></div>
        <div class="metric"><div class="label">耗时 / 记忆字符</div><div class="value">${esc(tr.duration_ms ?? 0)}ms / ${esc(sum.memory_chars ?? '-')}</div></div>
      </div>
    </div>`;

  // Section 1: Entered Context
  const enteredHtml = `
    <div class="card highlight">
      <div class="card-head">
        <h3 class="card-title">1. 最终进入上下文的记忆（Entered Context &amp; Scores · 共 ${entered.length} 项）</h3>
      </div>
      ${entered.length ? `<div class="ctx-grid">
        ${entered.map(item => `
          <div class="ctx-item">
            <div class="ctx-item-head">
              <div>${layerBadge(item.layer)} <span class="badge b-muted">${esc(item.kind)}</span></div>
              <span class="muted mono" style="font-size:11px">${esc(item.char_count ?? 0)} chars</span>
            </div>
            <div class="mono" style="font-size:12px;font-weight:600;margin-bottom:3px">${esc(item.reference || item.title)}</div>
            ${item.match_reason ? `<div class="muted" style="font-size:11px">${esc(item.match_reason)}</div>` : ''}
            ${renderScoreChips(item.scores)}
            <details open>
              <summary>内容预览</summary>
              <div class="preview" style="margin-top:4px">${esc(item.content_preview || '')}</div>
            </details>
          </div>`).join('')}
      </div>` : '<div class="muted">本轮无记忆项进入上下文。</div>'}
    </div>`;

  // Section 2: 8-Stage Elimination Funnel
  const stages = (funnel && funnel.stages) || [];
  const funnelHtml = `
    <div class="card">
      <div class="card-head">
        <h3 class="card-title">2. 八阶段淘汰漏斗（8-Stage Elimination Funnel: Stage 1 → Stage 8）</h3>
        <div style="display:flex;gap:6px">
          <button class="btn" onclick="STATE.expandedStages = new Set([1,2,3,4,5,6,7,8]); renderMemoryDetail(STATE.currentMemoryDetail);">全部展开</button>
          <button class="btn" onclick="STATE.expandedStages.clear(); renderMemoryDetail(STATE.currentMemoryDetail);">全部折叠</button>
        </div>
      </div>
      ${stages.length ? stages.map(st => {
        const exp = STATE.expandedStages.has(st.stage_index);
        const total = Math.max(1, st.input_count || 0);
        const passPct = st.input_count ? ((st.passed_count / total) * 100).toFixed(1) : '0';
        const elimPct = st.input_count ? ((st.eliminated_count / total) * 100).toFixed(1) : '0';
        const metaChips = Object.entries(st.metadata || {})
          .filter(([, v]) => v !== null && v !== undefined && v !== '' && !(Array.isArray(v) && v.length === 0))
          .slice(0, 10)
          .map(([k, v]) => `<span class="badge b-muted mono">${esc(k)}: ${esc(Array.isArray(v) ? v.join(', ') : v)}</span>`)
          .join('');
        return `<div class="funnel-stage${exp ? ' expanded' : ''}">
          <div class="funnel-head" onclick="toggleStage(${Number(st.stage_index)})">
            <div>
              <strong>${esc(st.title)}</strong>
              <span class="muted mono" style="font-size:11px;margin-left:6px">(${esc(st.stage_key)})</span>
            </div>
            <div class="funnel-bar-track" title="通过 ${esc(st.passed_count)} / 淘汰 ${esc(st.eliminated_count)}">
              <div class="funnel-bar-pass" style="width:${passPct}%"></div>
              <div class="funnel-bar-elim" style="width:${elimPct}%"></div>
            </div>
            <div class="funnel-counts">
              输入 <strong>${esc(st.input_count)}</strong> →
              <span style="color:var(--green)">通过 ${esc(st.passed_count)}</span> /
              <span style="color:var(--red)">淘汰 ${esc(st.eliminated_count)}</span>
              <span class="muted" style="margin-left:6px">${exp ? '▾' : '▸'}</span>
            </div>
          </div>
          ${exp ? `
            <div class="funnel-body">
              ${metaChips ? `<div class="funnel-meta">${metaChips}</div>` : ''}
              <div class="funnel-cols">
                <div class="funnel-col">
                  <h4><span style="color:var(--green)">本阶段通过项 (Passed)</span><span class="badge b-green">${esc(st.passed_count)}</span></h4>
                  ${(st.passed || []).length ? st.passed.map(it => `
                    <div class="stage-entry">
                      <div class="stage-entry-top">
                        <div>${layerBadge(it.layer)} <span class="mono" style="font-weight:600">${esc(it.reference)}</span></div>
                        <span class="badge b-green mono">${esc(it.reason)}</span>
                      </div>
                      <div class="muted" style="font-size:11px">${esc(it.kind)}${it.subject ? ' · ' + esc(it.subject) : ''}</div>
                      ${renderScoreChips(it.scores)}
                      <div class="preview">${esc(it.content_preview)}</div>
                    </div>`).join('') : '<div class="muted">本阶段无通过项</div>'}
                </div>
                <div class="funnel-col">
                  <h4><span style="color:var(--red)">本阶段淘汰项 (Eliminated)</span><span class="badge b-red">${esc(st.eliminated_count)}</span></h4>
                  ${(st.eliminated || []).length ? st.eliminated.map(it => `
                    <div class="stage-entry">
                      <div class="stage-entry-top">
                        <div>${layerBadge(it.layer)} <span class="mono" style="font-weight:600">${esc(it.reference)}</span></div>
                        <span class="badge b-red mono">${esc(it.reason)}</span>
                      </div>
                      <div class="muted" style="font-size:11px">${esc(it.kind)}${it.subject ? ' · ' + esc(it.subject) : ''}</div>
                      ${renderScoreChips(it.scores)}
                      <div class="preview">${esc(it.content_preview)}</div>
                    </div>`).join('') : '<div class="muted">本阶段无淘汰项</div>'}
                </div>
              </div>
            </div>` : ''}
        </div>`;
      }).join('') : '<div class="muted">该历史 Trace 未记录八阶段淘汰漏斗。</div>'}
    </div>`;

  // Section 3: All Cards Inventory
  const searchLower = (STATE.cardSearch || '').trim().toLowerCase();
  const filteredCards = allCards.filter(c => {
    if (STATE.cardFilter !== 'all' && c.final_outcome !== STATE.cardFilter) return false;
    if (searchLower) {
      const hay = [c.card_id, c.kind, c.subject, c.attribute, c.content_preview, (c.keywords || []).join(' '), c.eliminated_reason]
        .join(' ').toLowerCase();
      if (!hay.includes(searchLower)) return false;
    }
    return true;
  });
  const outcomeBadge = (o) => o === 'entered_context'
    ? '<span class="badge b-green">已进入上下文</span>'
    : o === 'pinned_in_l3'
      ? '<span class="badge b-purple">L3置顶</span>'
      : '<span class="badge b-red">被淘汰</span>';

  const cardsHtml = `
    <div class="card">
      <div class="card-head">
        <h3 class="card-title">3. 全量卡片总览（All Cards in Scope · ${filteredCards.length} / ${allCards.length}）</h3>
        <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center">
          <button class="pill-btn${STATE.cardFilter==='all'?' active':''}" onclick="setCardFilter('all')">全部 (${allCards.length})</button>
          <button class="pill-btn${STATE.cardFilter==='entered_context'?' active':''}" onclick="setCardFilter('entered_context')">已进入上下文 (${allCards.filter(c=>c.final_outcome==='entered_context').length})</button>
          <button class="pill-btn${STATE.cardFilter==='pinned_in_l3'?' active':''}" onclick="setCardFilter('pinned_in_l3')">L3置顶 (${allCards.filter(c=>c.final_outcome==='pinned_in_l3').length})</button>
          <button class="pill-btn${STATE.cardFilter==='eliminated'?' active':''}" onclick="setCardFilter('eliminated')">被淘汰 (${allCards.filter(c=>c.final_outcome==='eliminated').length})</button>
          <input type="text" placeholder="搜索卡片内容/ID…" value="${esc(STATE.cardSearch)}" oninput="setCardSearch(this.value)" style="width:170px" />
        </div>
      </div>
      ${filteredCards.length ? `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>卡片</th>
                <th>类别 / 主体 / 状态</th>
                <th>最终去向</th>
                <th>淘汰阶段与原因</th>
                <th>得分 (BM25 / Vec / RRF / PPR / Rerank / Final)</th>
                <th>内容预览</th>
              </tr>
            </thead>
            <tbody>
              ${filteredCards.map(c => {
                const sc = c.scores || {};
                const scoreText = [
                  fmtNum(sc.bm25_score, 2),
                  fmtNum(sc.vector_score, 3),
                  fmtNum(sc.rrf_score, 4),
                  fmtNum(sc.ppr_score, 3),
                  fmtNum(sc.rerank_score, 3),
                  fmtNum(sc.final_score, 4),
                ].join(' / ');
                return `<tr>
                  <td class="mono">${esc(c.card_id)}<div class="muted">rev ${esc(c.revision)}</div></td>
                  <td>
                    <span class="badge b-blue">${esc(c.kind)}</span>
                    <div class="muted" style="font-size:11px;margin-top:2px">${esc(c.subject || '-')} · ${esc(c.status)}</div>
                  </td>
                  <td>${outcomeBadge(c.final_outcome)}</td>
                  <td>${c.eliminated_at_stage ? `<span class="badge b-amber">Stage ${esc(c.eliminated_at_stage)}</span> <span class="mono" style="font-size:11px">${esc(c.eliminated_reason || '')}</span>` : '<span class="muted">-</span>'}</td>
                  <td class="mono" style="font-size:11px;white-space:nowrap">${esc(scoreText)}</td>
                  <td class="preview" style="max-width:340px">${esc(c.content_preview)}</td>
                </tr>`;
              }).join('')}
            </tbody>
          </table>
        </div>` : '<div class="muted">当前过滤条件下无卡片。</div>'}
    </div>`;

  document.getElementById('main-content').innerHTML = renderLivePreviewBox() + headerHtml + enteredHtml + funnelHtml + cardsHtml;
}

(function init() {
  try {
    const saved = sessionStorage.getItem('ethbot_debug_token');
    if (saved) document.getElementById('token-input').value = saved;
  } catch (_) {}
  const params = new URLSearchParams(window.location.search);
  const mod = params.get('module');
  const traceId = params.get('trace_id') || params.get('turn_id');
  if (mod === 'memory' || mod === 'perception') {
    STATE.module = mod;
    document.getElementById('tab-perception').classList.toggle('active', mod === 'perception');
    document.getElementById('tab-memory').classList.toggle('active', mod === 'memory');
    document.getElementById('sidebar-title').textContent =
      mod === 'perception' ? 'Perception 轮次列表' : 'Memory 轮次列表';
  }
  refreshAll(traceId);
})();
</script>
</body>
</html>
"""
