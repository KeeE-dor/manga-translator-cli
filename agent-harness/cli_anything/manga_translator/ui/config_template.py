"""Config template."""

from __future__ import annotations

_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>manga-translator-cli 可视化调参</title>
<style>
  :root {
    --bg: #f6f7f9;
    --panel: #ffffff;
    --panel-2: #f0f2f5;
    --text: #1c2431;
    --muted: #64748b;
    --border: #e2e8f0;
    --accent: #2563eb;
    --accent-hover: #1d4ed8;
    --accent-soft: #eff6ff;
    --danger: #dc2626;
    --ok: #16a34a;
    --warn: #d97706;
    --radius: 10px;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f141c;
      --panel: #161d27;
      --panel-2: #1e2736;
      --text: #e6edf5;
      --muted: #94a3b8;
      --border: #2a3444;
      --accent: #3b82f6;
      --accent-hover: #60a5fa;
      --accent-soft: rgba(59, 130, 246, 0.14);
      --danger: #f87171;
      --ok: #4ade80;
      --warn: #fbbf24;
      --shadow: 0 1px 4px rgba(0, 0, 0, 0.3);
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    flex-direction: column;
    min-width: 210px;
  }
  .brand strong { font-size: 15px; letter-spacing: -0.01em; }
  .brand span { font-size: 11px; color: var(--muted); font-family: ui-monospace, Consolas, monospace; }
  .mode-pill {
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }
  .search-wrap { flex: 1; min-width: 200px; max-width: 420px; }
  .search-wrap input {
    width: 100%;
    padding: 8px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-size: 13px;
    outline: none;
  }
  .search-wrap input:focus { border-color: var(--accent); background: var(--panel); }
  .toolbar-actions { display: flex; align-items: center; gap: 8px; margin-left: auto; flex-wrap: wrap; }
  button, .btn-label {
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 8px;
    font-size: 13px;
    cursor: pointer;
    font-weight: 500;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover, .btn-label:hover { background: var(--panel-2); }
  button.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  button.primary:hover { background: var(--accent-hover); }
  button.danger { color: var(--danger); }
  .toggle-inline {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }
  .layout {
    flex: 1;
    display: flex;
    min-height: 0;
  }
  aside {
    width: 230px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    overflow-y: auto;
    padding: 10px;
    flex-shrink: 0;
  }
  .nav-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
    color: var(--text);
    margin-bottom: 2px;
  }
  .nav-item:hover { background: var(--panel-2); }
  .nav-item.active {
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }
  .badge {
    font-size: 11px;
    padding: 1px 6px;
    border-radius: 999px;
    background: var(--panel-2);
    color: var(--muted);
  }
  .badge.dirty {
    background: var(--accent);
    color: #fff;
  }
  main {
    flex: 1;
    overflow-y: auto;
    padding: 20px 24px 60px;
  }
  .section-head {
    margin-bottom: 16px;
  }
  .section-head h2 { margin: 0 0 4px; font-size: 18px; }
  .section-head p { margin: 0; font-size: 13px; color: var(--muted); }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
    gap: 12px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 13px 14px;
    box-shadow: var(--shadow);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card.modified { border-color: var(--accent); }
  .card-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
  }
  .card-title { font-size: 14px; font-weight: 600; line-height: 1.3; }
  .card-key {
    font-size: 11px;
    color: var(--muted);
    font-family: ui-monospace, Consolas, monospace;
    margin-top: 2px;
    word-break: break-all;
  }
  .card-desc { font-size: 12px; color: var(--muted); line-height: 1.45; }
  .type-tag {
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 6px;
    background: var(--panel-2);
    color: var(--muted);
    font-family: ui-monospace, Consolas, monospace;
    white-space: nowrap;
  }
  .control-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: auto;
  }
  .control-row input[type="text"],
  .control-row input[type="number"],
  .control-row select {
    flex: 1;
    min-width: 0;
    padding: 7px 9px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 13px;
  }
  .control-row input:focus, .control-row select:focus {
    outline: none;
    border-color: var(--accent);
  }
  .reset-mini {
    padding: 5px 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .card-meta {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--muted);
    font-family: ui-monospace, Consolas, monospace;
  }
  .switch {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    font-size: 13px;
  }
  .switch input { width: 38px; height: 21px; accent-color: var(--accent); cursor: pointer; }
  .toast {
    position: fixed;
    right: 20px;
    bottom: 20px;
    padding: 10px 16px;
    border-radius: 9px;
    background: #1e293b;
    color: #fff;
    font-size: 13px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    opacity: 0;
    transform: translateY(8px);
    transition: all 0.18s;
    pointer-events: none;
    z-index: 99;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
  .toast.ok { background: #15803d; }
  .toast.err { background: #b91c1c; }
  dialog {
    width: min(760px, 92vw);
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--panel);
    color: var(--text);
    padding: 18px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
  }
  dialog::backdrop { background: rgba(0, 0, 0, 0.45); }
  dialog pre {
    max-height: 55vh;
    overflow: auto;
    background: var(--bg);
    padding: 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    font-size: 12px;
    margin: 12px 0;
  }
  .empty {
    color: var(--muted);
    font-size: 14px;
    padding: 40px 0;
    text-align: center;
  }
  .rule-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 14px;
    flex-wrap: wrap;
  }
  .tab-btn.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .rule-table {
    width: 100%;
    border-collapse: collapse;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    font-size: 13px;
  }
  .rule-table th, .rule-table td {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: middle;
  }
  .rule-table th {
    background: var(--panel-2);
    font-size: 12px;
    color: var(--muted);
    font-weight: 600;
  }
  .rule-table input[type="text"], .rule-table input[type="number"] {
    width: 100%;
    padding: 5px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 12px;
    font-family: ui-monospace, Consolas, monospace;
  }
  .code-editor {
    width: 100%;
    min-height: 300px;
    padding: 12px;
    border-radius: var(--radius);
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    font-family: ui-monospace, Consolas, monospace;
    font-size: 13px;
    line-height: 1.5;
    resize: vertical;
  }
  @media (max-width: 760px) {
    .layout { flex-direction: column; }
    aside { width: 100%; max-height: 160px; border-right: none; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 4px; }
    .nav-item { margin-bottom: 0; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <strong>manga-translator-cli 调参面板</strong>
    <span id="cfgPath">加载中...</span>
  </div>
  <span class="mode-pill" id="modePill">连接中</span>
  <div class="search-wrap">
    <input id="searchInput" type="search" placeholder="搜索参数名、中文说明或选项 (例如: ocr / font / batch)..." />
  </div>
  <div class="toolbar-actions">
    <label class="toggle-inline">
      <input id="onlyModified" type="checkbox" /> 仅看非默认值
    </label>
    <button id="previewBtn" type="button">预览 JSON</button>
    <label class="btn-label">导入 JSON<input id="importFile" type="file" accept=".json,application/json" hidden /></label>
    <button id="exportBtn" type="button">导出 JSON</button>
    <button id="resetBtn" class="danger" type="button">恢复默认</button>
    <button id="saveBtn" class="primary" type="button">保存配置</button>
  </div>
</header>
<div class="layout">
  <aside id="nav"></aside>
  <main id="main"></main>
</div>
<div id="toast" class="toast"></div>
<datalist id="fontFamilyList"></datalist>
<dialog id="jsonDialog">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <strong>当前 config.json 预览（含未保存改动）</strong>
    <button id="closeDialogBtn" type="button">关闭</button>
  </div>
  <pre id="jsonPreview"></pre>
  <div style="display:flex;gap:8px;justify-content:flex-end;">
    <button id="copyJsonBtn" type="button">复制 JSON</button>
    <button id="downloadJsonBtn" class="primary" type="button">下载 config.json</button>
  </div>
</dialog>

<script>
const EMBEDDED_SCHEMA = __EMBEDDED_SCHEMA__;
const IS_SERVER = EMBEDDED_SCHEMA === null;

let schema = null;
let workingConfig = {};
let workingRules = { text_replacements: { common: [], horizontal: [], vertical: [] }, rich_text_rules: { common: [], horizontal: [], vertical: [] } };
let workingAux = {};
let workingGlossaries = [];
let activeRuleGroup = "vertical";
let activeAuxFile = "filter_list.json";
let activeGlossaryName = "";
let activeSection = "quick";
let searchTerm = "";
let onlyModified = false;

const $ = (id) => document.getElementById(id);

function showToast(msg, kind = "") {
  const el = $("toast");
  el.textContent = msg;
  el.className = "toast show " + kind;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => { el.className = "toast"; }, 2600);
}

function deepClone(v) { return JSON.parse(JSON.stringify(v)); }

function getVal(name) {
  const parts = name.split(".");
  if (parts.length === 1) return workingConfig[parts[0]];
  const [sec, key] = parts;
  return workingConfig[sec] ? workingConfig[sec][key] : undefined;
}

function setVal(name, value) {
  const parts = name.split(".");
  if (parts.length === 1) {
    workingConfig[parts[0]] = value;
  } else {
    const [sec, key] = parts;
    if (!workingConfig[sec] || typeof workingConfig[sec] !== "object") workingConfig[sec] = {};
    workingConfig[sec][key] = value;
  }
}

function sameVal(a, b) {
  if (a === b) return true;
  if (a === null || a === undefined) return b === null || b === undefined;
  return JSON.stringify(a) === JSON.stringify(b);
}

function fmtVal(v) {
  if (v === null || v === undefined) return "null";
  if (typeof v === "string") return v === "" ? '""' : v;
  return String(v);
}

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isOptional(typeStr) {
  return String(typeStr || "").startsWith("Optional[");
}

function baseType(typeStr) {
  let t = String(typeStr || "str");
  if (t.startsWith("Optional[") && t.endsWith("]")) t = t.slice(9, -1);
  return t;
}

function renderNav() {
  const nav = $("nav");
  nav.innerHTML = "";
  for (const sec of schema.sections) {
    const isRuleSec = sec.id === "text_replacements" || sec.id === "rich_text_rules";
    let countText = "";
    let modCount = 0;
    if (isRuleSec) {
      const doc = workingRules[sec.id] || { common: [], horizontal: [], vertical: [] };
      const total = (doc.common || []).length + (doc.horizontal || []).length + (doc.vertical || []).length;
      countText = String(total);
    } else if (sec.id === "aux_files") {
      countText = String(Object.keys(workingAux || {}).length);
    } else if (sec.id === "glossaries") {
      countText = String((workingGlossaries || []).length);
    } else {
      const items = schema.params.filter((p) =>
        sec.id === "quick" ? p.quick : p.section === sec.id
      );
      modCount = items.filter((p) => !sameVal(getVal(p.name), p.default)).length;
      countText = (modCount ? modCount + "/" : "") + items.length;
    }
    const div = document.createElement("div");
    div.className = "nav-item" + (activeSection === sec.id && !searchTerm ? " active" : "");
    div.innerHTML = `<span>${escHtml(sec.label)}</span><span class="badge ${modCount ? "dirty" : ""}">${escHtml(countText)}</span>`;
    div.onclick = () => {
      activeSection = sec.id;
      if (searchTerm) {
        searchTerm = "";
        $("searchInput").value = "";
      }
      renderNav();
      renderMain();
    };
    nav.appendChild(div);
  }
}

function makeControl(param) {
  const cur = getVal(param.name);
  const opt = isOptional(param.type);
  const bt = baseType(param.type);
  const wrap = document.createElement("div");
  wrap.className = "control-row";

  const onChanged = (newVal) => {
    setVal(param.name, newVal);
    renderNav();
    const card = wrap.closest(".card");
    if (card) card.classList.toggle("modified", !sameVal(newVal, param.default));
    const curSpan = card && card.querySelector("[data-cur]");
    if (curSpan) curSpan.textContent = "当前: " + fmtVal(newVal);
  };

  if (Array.isArray(param.choices) && param.choices.length > 0) {
    const sel = document.createElement("select");
    if (opt) {
      const noneOpt = document.createElement("option");
      noneOpt.value = "__NULL__";
      noneOpt.textContent = "(留空 / null)";
      sel.appendChild(noneOpt);
    }
    for (const c of param.choices) {
      const o = document.createElement("option");
      o.value = c;
      o.textContent = c;
      sel.appendChild(o);
    }
    sel.value = cur === null || cur === undefined ? "__NULL__" : String(cur);
    sel.onchange = () => onChanged(sel.value === "__NULL__" ? null : sel.value);
    wrap.appendChild(sel);
  } else if (bt === "bool" && !opt) {
    const lbl = document.createElement("label");
    lbl.className = "switch";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = Boolean(cur);
    const txt = document.createElement("span");
    txt.textContent = cb.checked ? "开启 (true)" : "关闭 (false)";
    cb.onchange = () => {
      txt.textContent = cb.checked ? "开启 (true)" : "关闭 (false)";
      onChanged(cb.checked);
    };
    lbl.appendChild(cb);
    lbl.appendChild(txt);
    wrap.appendChild(lbl);
  } else if (bt === "bool" && opt) {
    const sel = document.createElement("select");
    [
      ["__NULL__", "跟随默认 (null)"],
      ["true", "开启 (true)"],
      ["false", "关闭 (false)"],
    ].forEach(([v, t]) => {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = t;
      sel.appendChild(o);
    });
    sel.value = cur === null || cur === undefined ? "__NULL__" : String(cur);
    sel.onchange = () => onChanged(sel.value === "__NULL__" ? null : sel.value === "true");
    wrap.appendChild(sel);
  } else if (bt === "int" || bt === "float") {
    const inp = document.createElement("input");
    inp.type = "number";
    inp.step = bt === "int" ? "1" : "any";
    inp.placeholder = opt ? "留空为 null" : String(param.default ?? "");
    inp.value = cur === null || cur === undefined ? "" : String(cur);
    inp.oninput = () => {
      const raw = inp.value.trim();
      if (raw === "") {
        onChanged(opt ? null : param.default);
        return;
      }
      if (bt === "int") {
        if (/^-?\d+$/.test(raw)) onChanged(parseInt(raw, 10));
      } else {
        const num = parseFloat(raw);
        if (!Number.isNaN(num)) onChanged(num);
      }
    };
    wrap.appendChild(inp);
  } else {
    const inp = document.createElement("input");
    inp.type = "text";
    if (param.name === "render.font_family") {
      inp.setAttribute("list", "fontFamilyList");
      inp.placeholder = "可从 fonts/ 下拉选择或手填系统字体名";
    } else {
      inp.placeholder = opt ? "留空为 null" : "";
    }
    inp.value = cur === null || cur === undefined ? "" : String(cur);
    inp.oninput = () => {
      const raw = inp.value;
      onChanged(raw === "" && opt ? null : raw);
    };
    if (param.name === "render.font_family") {
      const box = document.createElement("div");
      box.style.display = "flex";
      box.style.flexDirection = "column";
      box.style.gap = "6px";
      box.style.flex = "1";
      box.appendChild(inp);
      const fonts = Array.isArray(SCHEMA && SCHEMA.fonts) ? SCHEMA.fonts : [];
      if (fonts.length > 0) {
        const fontSel = document.createElement("select");
        const ph = document.createElement("option");
        ph.value = "";
        ph.textContent = `-- 从 fonts/ 文件夹选择（共 ${fonts.length} 个字体）--`;
        fontSel.appendChild(ph);
        let matched = false;
        fonts.forEach((f) => {
          const fam = String(f.family || "");
          if (!fam) return;
          const o = document.createElement("option");
          o.value = fam;
          o.textContent = f.file ? `${fam} (${f.file})` : fam;
          if (fam === inp.value) {
            o.selected = true;
            matched = true;
          }
          fontSel.appendChild(o);
        });
        if (!matched) ph.selected = true;
        fontSel.onchange = () => {
          if (fontSel.value) {
            inp.value = fontSel.value;
            onChanged(fontSel.value);
          }
        };
        inp.addEventListener("input", () => {
          fontSel.value = fonts.some((f) => f.family === inp.value) ? inp.value : "";
        });
        box.appendChild(fontSel);
      }
      wrap.appendChild(box);
    } else {
      wrap.appendChild(inp);
    }
  }

  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "reset-mini";
  resetBtn.title = "恢复此项为默认值";
  resetBtn.textContent = "重置";
  resetBtn.onclick = () => {
    setVal(param.name, param.default);
    renderNav();
    renderMain();
  };
  wrap.appendChild(resetBtn);
  return wrap;
}

function yamlSerializeObj(obj, indent) {
  const pad = " ".repeat(indent);
  const entries = Object.entries(obj || {});
  if (!entries.length) return "{}";
  const out = [];
  for (const [k, v] of entries) {
    if (v && typeof v === "object" && !Array.isArray(v)) {
      const sub = Object.keys(v).length ? "\n" + yamlSerializeObj(v, indent + 2) : " {}";
      out.push(`${pad}${k}:${sub}`);
    } else if (typeof v === "boolean" || typeof v === "number" || v === null) {
      out.push(`${pad}${k}: ${v === null ? "null" : String(v)}`);
    } else {
      out.push(`${pad}${k}: ${JSON.stringify(String(v))}`);
    }
  }
  return out.join("\n");
}

function dumpSimpleYaml(kind, doc) {
  const esc = (s) => JSON.stringify(String(s ?? ""));
  const lines = [];
  for (const g of ["common", "horizontal", "vertical"]) {
    const list = (doc && doc[g]) || [];
    if (!list.length) {
      lines.push(`${g}: []`);
      continue;
    }
    lines.push(`${g}:`);
    for (const r of list) {
      if (kind === "text_replacements") {
        lines.push(`- pattern: ${esc(r.pattern || "")}`);
        lines.push(`  replace: ${esc(r.replace || "")}`);
        if (r.regex) lines.push(`  regex: true`);
        if (r.enabled === false) lines.push(`  enabled: false`);
        if (r.comment) lines.push(`  comment: ${esc(r.comment)}`);
      } else {
        lines.push(`- enabled: ${r.enabled === false ? "false" : "true"}`);
        lines.push(`  pattern: ${esc(r.pattern || "")}`);
        lines.push(`  regex: ${r.regex ? "true" : "false"}`);
        const st = r.style && typeof r.style === "object" ? r.style : {};
        if (Object.keys(st).length) {
          lines.push(`  style:\n${yamlSerializeObj(st, 4)}`);
        } else {
          lines.push(`  style: {}`);
        }
        lines.push(`  ruby: ${esc(r.ruby || "")}`);
        lines.push(`  tcy: ${r.tcy ? "true" : "false"}`);
        lines.push(`  comment: ${esc(r.comment || "")}`);
      }
    }
  }
  return lines.join("\n") + "\n";
}

function downloadRulesYaml(kind) {
  const text = dumpSimpleYaml(kind, workingRules[kind]);
  const fname = kind === "text_replacements" ? "text_replacements.yaml" : "rich_text_rules.yaml";
  const blob = new Blob([text], { type: "text/yaml;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = fname;
  a.click();
  URL.revokeObjectURL(a.href);
  showToast(`已导出 ${fname}`, "ok");
}

async function saveRules(kind) {
  if (!IS_SERVER) {
    downloadRulesYaml(kind);
    return;
  }
  try {
    const resp = await fetch("/api/rules", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, data: workingRules[kind] }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "保存规则失败");
    schema = data.schema;
    syncWorkingExtrasFromSchema();
    renderNav();
    renderMain();
    showToast(`已保存 ${kind}.yaml`, "ok");
  } catch (err) {
    showToast("保存失败: " + err.message, "err");
  }
}

function renderRulesSection(kind) {
  const main = $("main");
  const meta = schema.sections.find((s) => s.id === kind) || { label: kind, description: "" };
  const doc = workingRules[kind] || { common: [], horizontal: [], vertical: [] };
  const list = doc[activeRuleGroup] || [];

  const head = document.createElement("div");
  head.className = "section-head";
  head.innerHTML = `<h2>${escHtml(meta.label)}</h2><p>${escHtml(meta.description)}</p>`;
  main.appendChild(head);

  const bar = document.createElement("div");
  bar.className = "rule-bar";
  const groupLabels = { common: "通用 common", horizontal: "横排 horizontal", vertical: "竖排 vertical" };
  for (const g of ["common", "horizontal", "vertical"]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tab-btn" + (activeRuleGroup === g ? " active" : "");
    btn.textContent = `${groupLabels[g]} (${(doc[g] || []).length})`;
    btn.onclick = () => { activeRuleGroup = g; renderMain(); };
    bar.appendChild(btn);
  }
  const addBtn = document.createElement("button");
  addBtn.type = "button";
  addBtn.textContent = "+ 新增规则";
  addBtn.onclick = () => {
    if (kind === "text_replacements") {
      list.push({ pattern: "", replace: "", regex: false, enabled: true, comment: "" });
    } else {
      list.push({ enabled: true, pattern: "", regex: false, style: { transform: { rotation: -90.0 } }, ruby: "", tcy: false, comment: "" });
    }
    renderNav();
    renderMain();
  };
  bar.appendChild(addBtn);

  const impLbl = document.createElement("label");
  impLbl.className = "btn-label";
  impLbl.textContent = "导入 YAML";
  const impInput = document.createElement("input");
  impInput.type = "file";
  impInput.accept = ".yaml,.yml,text/yaml";
  impInput.hidden = true;
  impInput.onchange = async (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    if (!IS_SERVER) {
      showToast("导入 YAML 需要直连模式（运行 manga-translator-cli config ui）", "err");
      e.target.value = "";
      return;
    }
    try {
      const yamlText = await f.text();
      const resp = await fetch("/api/rules/import-yaml", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind, yaml_text: yamlText }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "导入失败");
      schema = data.schema;
      syncWorkingExtrasFromSchema();
      renderNav();
      renderMain();
      showToast(`已导入并保存 ${kind}.yaml`, "ok");
    } catch (err) {
      showToast("导入失败: " + err.message, "err");
    }
    e.target.value = "";
  };
  impLbl.appendChild(impInput);
  bar.appendChild(impLbl);

  const expBtn = document.createElement("button");
  expBtn.type = "button";
  expBtn.textContent = "导出 YAML";
  expBtn.onclick = () => downloadRulesYaml(kind);
  bar.appendChild(expBtn);

  const saveRuleBtn = document.createElement("button");
  saveRuleBtn.type = "button";
  saveRuleBtn.className = "primary";
  saveRuleBtn.textContent = IS_SERVER ? "保存规则到 YAML" : "保存(导出 YAML)";
  saveRuleBtn.onclick = () => saveRules(kind);
  bar.appendChild(saveRuleBtn);
  main.appendChild(bar);

  const q = searchTerm.trim().toLowerCase();
  const indexedRows = list
    .map((rule, idx) => ({ rule, idx }))
    .filter(({ rule }) => {
      if (!q) return true;
      const hay = [rule.pattern, rule.replace, rule.comment, rule.ruby].join(" ").toLowerCase();
      return hay.includes(q);
    });

  if (!indexedRows.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = q ? "当前分组没有匹配的规则。" : "当前分组暂无规则，点击「+ 新增规则」添加。";
    main.appendChild(empty);
    return;
  }

  const table = document.createElement("table");
  table.className = "rule-table";
  const thead = document.createElement("thead");
  if (kind === "text_replacements") {
    thead.innerHTML = "<tr><th style='width:54px'>启用</th><th style='width:22%'>匹配 pattern</th><th style='width:22%'>替换为 replace</th><th style='width:54px'>正则</th><th>备注 comment</th><th style='width:68px'>操作</th></tr>";
  } else {
    thead.innerHTML = "<tr><th style='width:54px'>启用</th><th style='width:26%'>匹配 pattern</th><th style='width:54px'>正则</th><th style='width:90px'>旋转角度</th><th style='width:64px'>纵中横</th><th>备注 comment</th><th style='width:68px'>操作</th></tr>";
  }
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  indexedRows.forEach(({ rule, idx }) => {
    const tr = document.createElement("tr");

    const tdEn = document.createElement("td");
    const cbEn = document.createElement("input");
    cbEn.type = "checkbox";
    cbEn.checked = rule.enabled !== false;
    cbEn.onchange = () => { rule.enabled = cbEn.checked; };
    tdEn.appendChild(cbEn);
    tr.appendChild(tdEn);

    const tdPat = document.createElement("td");
    const inPat = document.createElement("input");
    inPat.type = "text";
    inPat.value = String(rule.pattern ?? "");
    inPat.oninput = () => { rule.pattern = inPat.value; };
    tdPat.appendChild(inPat);
    tr.appendChild(tdPat);

    if (kind === "text_replacements") {
      const tdRep = document.createElement("td");
      const inRep = document.createElement("input");
      inRep.type = "text";
      inRep.value = String(rule.replace ?? "");
      inRep.oninput = () => { rule.replace = inRep.value; };
      tdRep.appendChild(inRep);
      tr.appendChild(tdRep);

      const tdRx = document.createElement("td");
      const cbRx = document.createElement("input");
      cbRx.type = "checkbox";
      cbRx.checked = Boolean(rule.regex);
      cbRx.onchange = () => { rule.regex = cbRx.checked; };
      tdRx.appendChild(cbRx);
      tr.appendChild(tdRx);
    } else {
      const tdRx = document.createElement("td");
      const cbRx = document.createElement("input");
      cbRx.type = "checkbox";
      cbRx.checked = Boolean(rule.regex);
      cbRx.onchange = () => { rule.regex = cbRx.checked; };
      tdRx.appendChild(cbRx);
      tr.appendChild(tdRx);

      const tdRot = document.createElement("td");
      const inRot = document.createElement("input");
      inRot.type = "number";
      inRot.step = "any";
      const curRot = Number(((rule.style || {}).transform || {}).rotation || 0);
      inRot.value = String(curRot);
      inRot.oninput = () => {
        const v = Number(inRot.value);
        if (!Number.isNaN(v)) {
          if (v === 0) {
            if (rule.style && rule.style.transform) {
              delete rule.style.transform.rotation;
              if (!Object.keys(rule.style.transform).length) delete rule.style.transform;
            }
          } else {
            rule.style = rule.style || {};
            rule.style.transform = Object.assign({}, rule.style.transform || {}, { rotation: v });
          }
        }
      };
      tdRot.appendChild(inRot);
      tr.appendChild(tdRot);

      const tdTcy = document.createElement("td");
      const cbTcy = document.createElement("input");
      cbTcy.type = "checkbox";
      cbTcy.checked = Boolean(rule.tcy);
      cbTcy.onchange = () => { rule.tcy = cbTcy.checked; };
      tdTcy.appendChild(cbTcy);
      tr.appendChild(tdTcy);
    }

    const tdCmt = document.createElement("td");
    const inCmt = document.createElement("input");
    inCmt.type = "text";
    inCmt.value = String(rule.comment ?? "");
    inCmt.oninput = () => { rule.comment = inCmt.value; };
    tdCmt.appendChild(inCmt);
    tr.appendChild(tdCmt);

    const tdDel = document.createElement("td");
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "danger reset-mini";
    delBtn.textContent = "删除";
    delBtn.onclick = () => {
      list.splice(idx, 1);
      renderNav();
      renderMain();
    };
    tdDel.appendChild(delBtn);
    tr.appendChild(tdDel);

    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  main.appendChild(table);
}

function renderAuxSection() {
  const main = $("main");
  const meta = schema.sections.find((s) => s.id === "aux_files") || { label: "过滤词与辅助文件", description: "" };
  const head = document.createElement("div");
  head.className = "section-head";
  head.innerHTML = `<h2>${escHtml(meta.label)}</h2><p>${escHtml(meta.description)}</p>`;
  main.appendChild(head);

  const names = Object.keys(workingAux || {});
  if (!names.length) {
    main.innerHTML += '<div class="empty">暂无辅助配置文件。</div>';
    return;
  }
  if (!workingAux[activeAuxFile]) activeAuxFile = names[0];
  const cur = workingAux[activeAuxFile];

  const bar = document.createElement("div");
  bar.className = "rule-bar";
  for (const name of names) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tab-btn" + (activeAuxFile === name ? " active" : "");
    btn.textContent = name;
    btn.onclick = () => { activeAuxFile = name; renderMain(); };
    bar.appendChild(btn);
  }
  const saveAuxBtn = document.createElement("button");
  saveAuxBtn.type = "button";
  saveAuxBtn.className = "primary";
  saveAuxBtn.textContent = IS_SERVER ? `保存 ${cur.name}` : `导出 ${cur.name}`;
  saveAuxBtn.onclick = async () => {
    if (!IS_SERVER) {
      const blob = new Blob([cur.content || ""], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = cur.name;
      a.click();
      URL.revokeObjectURL(a.href);
      showToast(`已导出 ${cur.name}`, "ok");
      return;
    }
    try {
      const resp = await fetch("/api/aux", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: cur.name, content: cur.content }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "保存失败");
      schema = data.schema;
      syncWorkingExtrasFromSchema();
      renderMain();
      showToast(`已保存 ${cur.name}`, "ok");
    } catch (err) {
      showToast("保存失败: " + err.message, "err");
    }
  };
  bar.appendChild(saveAuxBtn);
  main.appendChild(bar);

  const desc = document.createElement("p");
  desc.style.cssText = "font-size:12px;color:var(--muted);margin:0 0 8px;";
  desc.textContent = `${cur.description}（${cur.path}）`;
  main.appendChild(desc);

  const ta = document.createElement("textarea");
  ta.className = "code-editor";
  ta.value = cur.content || "";
  ta.oninput = () => { cur.content = ta.value; };
  main.appendChild(ta);
}

function renderGlossariesSection() {
  const main = $("main");
  const meta = schema.sections.find((s) => s.id === "glossaries") || { label: "术语表 glossaries", description: "" };
  const head = document.createElement("div");
  head.className = "section-head";
  head.innerHTML = `<h2>${escHtml(meta.label)}</h2><p>${escHtml(meta.description)}</p>`;
  main.appendChild(head);

  const bar = document.createElement("div");
  bar.className = "rule-bar";
  for (const g of workingGlossaries) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tab-btn" + (activeGlossaryName === g.name ? " active" : "");
    btn.textContent = g.name;
    btn.onclick = () => { activeGlossaryName = g.name; renderMain(); };
    bar.appendChild(btn);
  }
  const newBtn = document.createElement("button");
  newBtn.type = "button";
  newBtn.textContent = "+ 新建术语表";
  newBtn.onclick = () => {
    const raw = prompt("输入术语表文件名（如 my_manga.yaml）：");
    if (!raw || !raw.trim()) return;
    const fname = raw.trim().endsWith(".yaml") || raw.trim().endsWith(".yml") ? raw.trim() : raw.trim() + ".yaml";
    if (!workingGlossaries.some((x) => x.name === fname)) {
      workingGlossaries.push({ name: fname, path: `dict/glossaries/${fname}`, content: "Person:\n  - original: \"\"\n    translation: \"\"\n" });
    }
    activeGlossaryName = fname;
    renderNav();
    renderMain();
  };
  bar.appendChild(newBtn);
  main.appendChild(bar);

  if (!workingGlossaries.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "dict/glossaries/ 暂无术语表，点击「+ 新建术语表」创建。";
    main.appendChild(empty);
    return;
  }
  let cur = workingGlossaries.find((g) => g.name === activeGlossaryName);
  if (!cur) {
    cur = workingGlossaries[0];
    activeGlossaryName = cur.name;
  }

  const actBar = document.createElement("div");
  actBar.className = "rule-bar";
  const saveBtn = document.createElement("button");
  saveBtn.type = "button";
  saveBtn.className = "primary";
  saveBtn.textContent = IS_SERVER ? `保存 ${cur.name}` : `导出 ${cur.name}`;
  saveBtn.onclick = async () => {
    if (!IS_SERVER) {
      const blob = new Blob([cur.content || ""], { type: "text/yaml;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = cur.name;
      a.click();
      URL.revokeObjectURL(a.href);
      showToast(`已导出 ${cur.name}`, "ok");
      return;
    }
    try {
      const resp = await fetch("/api/glossary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "save", name: cur.name, content: cur.content }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "保存失败");
      schema = data.schema;
      syncWorkingExtrasFromSchema();
      renderNav();
      renderMain();
      showToast(`已保存 ${cur.name}`, "ok");
    } catch (err) {
      showToast("保存失败: " + err.message, "err");
    }
  };
  actBar.appendChild(saveBtn);

  if (IS_SERVER) {
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "danger";
    delBtn.textContent = "删除此术语表";
    delBtn.onclick = async () => {
      if (!confirm(`确定删除术语表 ${cur.name} 吗？`)) return;
      try {
        const resp = await fetch("/api/glossary", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "delete", name: cur.name }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.error || "删除失败");
        schema = data.schema;
        activeGlossaryName = "";
        syncWorkingExtrasFromSchema();
        renderNav();
        renderMain();
        showToast(`已删除 ${cur.name}`, "ok");
      } catch (err) {
        showToast("删除失败: " + err.message, "err");
      }
    };
    actBar.appendChild(delBtn);
  }
  main.appendChild(actBar);

  const ta = document.createElement("textarea");
  ta.className = "code-editor";
  ta.value = cur.content || "";
  ta.oninput = () => { cur.content = ta.value; };
  main.appendChild(ta);
}

function renderMain() {
  const main = $("main");
  main.innerHTML = "";

  const q = searchTerm.trim().toLowerCase();
  if (activeSection === "text_replacements" || activeSection === "rich_text_rules") {
    renderRulesSection(activeSection);
    return;
  }
  if (!q && activeSection === "aux_files") {
    renderAuxSection();
    return;
  }
  if (!q && activeSection === "glossaries") {
    renderGlossariesSection();
    return;
  }
  let items = schema.params.filter((p) => {
    if (q) {
      const hay = [
        p.name,
        p.label,
        p.description,
        p.section,
        Array.isArray(p.choices) ? p.choices.join(" ") : "",
      ].join(" ").toLowerCase();
      return hay.includes(q);
    }
    return activeSection === "quick" ? p.quick : p.section === activeSection;
  });

  if (onlyModified) {
    items = items.filter((p) => !sameVal(getVal(p.name), p.default));
  }

  const head = document.createElement("div");
  head.className = "section-head";
  if (q) {
    head.innerHTML = `<h2>搜索结果：${escHtml(q)}</h2><p>匹配到 ${items.length} 个参数</p>`;
  } else {
    const meta = schema.sections.find((s) => s.id === activeSection) || { label: activeSection, description: "" };
    head.innerHTML = `<h2>${escHtml(meta.label)}</h2><p>${escHtml(meta.description)}（共 ${items.length} 项）</p>`;
  }
  main.appendChild(head);

  if (items.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "没有匹配的参数。";
    main.appendChild(empty);
    return;
  }

  const grid = document.createElement("div");
  grid.className = "grid";
  for (const p of items) {
    const cur = getVal(p.name);
    const modified = !sameVal(cur, p.default);
    const card = document.createElement("div");
    card.className = "card" + (modified ? " modified" : "");
    card.innerHTML = `
      <div class="card-top">
        <div>
          <div class="card-title">${escHtml(p.label)}</div>
          <div class="card-key">${escHtml(p.name)}</div>
        </div>
        <span class="type-tag">${escHtml(p.type)}</span>
      </div>
      ${p.description ? `<div class="card-desc">${escHtml(p.description)}</div>` : ""}
    `;
    card.appendChild(makeControl(p));
    const meta = document.createElement("div");
    meta.className = "card-meta";
    meta.innerHTML = `<span>默认: ${escHtml(fmtVal(p.default))}</span><span data-cur>当前: ${escHtml(fmtVal(cur))}</span>`;
    card.appendChild(meta);
    grid.appendChild(card);
  }
  main.appendChild(grid);
}

function downloadJson() {
  const blob = new Blob([JSON.stringify(workingConfig, null, 2) + "\n"], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "config.json";
  a.click();
  URL.revokeObjectURL(a.href);
  showToast("已导出 config.json", "ok");
}

async function saveConfig() {
  if (!IS_SERVER) {
    downloadJson();
    return;
  }
  try {
    const resp = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(workingConfig),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "保存失败");
    schema = data.schema;
    workingConfig = deepClone(schema.config);
    renderNav();
    renderMain();
    showToast("已保存到 config/config.json", "ok");
  } catch (err) {
    showToast("保存失败: " + err.message, "err");
  }
}

async function resetAll() {
  if (!confirm("确定要把所有配置恢复为 config-example.json 默认值吗？")) return;
  if (!IS_SERVER) {
    for (const p of schema.params) setVal(p.name, p.default);
    renderNav();
    renderMain();
    showToast("已在页面中恢复默认（请导出覆盖）", "ok");
    return;
  }
  try {
    const resp = await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "重置失败");
    schema = data.schema;
    workingConfig = deepClone(schema.config);
    renderNav();
    renderMain();
    showToast("已恢复默认并写入 config.json", "ok");
  } catch (err) {
    showToast("重置失败: " + err.message, "err");
  }
}

function syncWorkingExtrasFromSchema() {
  const r = (schema && schema.rules) || {};
  workingRules = {
    text_replacements: deepClone((r.text_replacements && r.text_replacements.data) || { common: [], horizontal: [], vertical: [] }),
    rich_text_rules: deepClone((r.rich_text_rules && r.rich_text_rules.data) || { common: [], horizontal: [], vertical: [] }),
  };
  workingAux = deepClone((schema && schema.aux_files) || {});
  workingGlossaries = deepClone((schema && schema.glossaries) || []);
  const dl = $("fontFamilyList");
  if (dl) {
    dl.innerHTML = "";
    for (const f of ((schema && schema.fonts) || [])) {
      const opt = document.createElement("option");
      opt.value = f.family;
      opt.label = `${f.family} (${f.file})`;
      dl.appendChild(opt);
    }
  }
}

async function init() {
  try {
    if (IS_SERVER) {
      const resp = await fetch("/api/schema");
      if (!resp.ok) throw new Error("无法加载 /api/schema");
      schema = await resp.json();
      $("modePill").textContent = "直连保存模式";
      $("saveBtn").textContent = "保存配置";
    } else {
      schema = EMBEDDED_SCHEMA;
      $("modePill").textContent = "离线单文件模式";
      $("saveBtn").textContent = "保存(导出 JSON)";
    }
    workingConfig = deepClone(schema.config || {});
    syncWorkingExtrasFromSchema();
    $("cfgPath").textContent = schema.config_path || "config/config.json";
    renderNav();
    renderMain();
  } catch (err) {
    $("main").innerHTML = `<div class="empty">加载失败：${escHtml(err.message)}</div>`;
  }
}

$("searchInput").addEventListener("input", (e) => {
  searchTerm = e.target.value;
  renderNav();
  renderMain();
});
$("onlyModified").addEventListener("change", (e) => {
  onlyModified = e.target.checked;
  renderMain();
});
$("saveBtn").addEventListener("click", saveConfig);
$("exportBtn").addEventListener("click", downloadJson);
$("resetBtn").addEventListener("click", resetAll);
$("previewBtn").addEventListener("click", () => {
  $("jsonPreview").textContent = JSON.stringify(workingConfig, null, 2);
  $("jsonDialog").showModal();
});
$("closeDialogBtn").addEventListener("click", () => $("jsonDialog").close());
$("copyJsonBtn").addEventListener("click", async () => {
  await navigator.clipboard.writeText(JSON.stringify(workingConfig, null, 2));
  showToast("已复制 JSON", "ok");
});
$("downloadJsonBtn").addEventListener("click", downloadJson);
$("importFile").addEventListener("change", async (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("根节点必须是对象");
    workingConfig = parsed;
    renderNav();
    renderMain();
    showToast("已导入 JSON，记得点保存", "ok");
  } catch (err) {
    showToast("导入失败: " + err.message, "err");
  }
  e.target.value = "";
});

init();
</script>
</body>
</html>
"""
